"""Etudes complementaires (objectifs secondaires du sujet).

1. Anonymisation des capteurs : meme autoencodeur, avec (domain) ou sans (blind) les descriptions
   des capteurs -> le mode blind ne sait pas reconnaitre compteurs et angles, ni prioriser les
   temperatures et le contexte lors de la compression.
2. Sensibilite : CARE en fonction du quantile du seuil et du seuil de criticite (descriptif, sur
   les 95 evenements ; aucun choix n'est fait ici).
3. Choix des capteurs : nombre de variables retenues par parc et raisons des rejets.
"""
from __future__ import annotations

import json
import logging
from collections import Counter

import pandas as pd

from windcare.config import Paths, load_config
from windcare.data.loader import load_events
from windcare.evaluation.evaluate import evaluate_run, grid_search
from windcare.pipeline import run_all

log = logging.getLogger(__name__)


def _best(run: str) -> dict:
    f = Paths().run_dir(run) / "best_detection.json"
    return json.loads(f.read_text()) if f.exists() else {}


def anonymization(run: str, workers: int | None = None) -> pd.DataFrame:
    run_all(["autoencoder"], run=run, mode="blind", workers=workers)
    det = _best(run).get("per_model", {}).get("autoencoder") or _best(run).get("common") or {}
    cfg = load_config({"detection": det})
    summary, _ = evaluate_run(run, ["autoencoder", "autoencoder_blind"], cfg=cfg, save=False)
    return summary


def sensitivity(run: str, model: str) -> pd.DataFrame:
    det = _best(run).get("per_model", {}).get(model) or _best(run).get("common") or {}
    grid = {k: [v] for k, v in det.items()}
    grid["threshold_quantile"] = [0.98, 0.99, 0.995, 0.999]
    grid["criticality_threshold"] = [36, 72, 144]
    members = load_config()["models"]["ensemble"]["members"]
    models = members if model == "ensemble" else [model]
    g = grid_search(run, models, grid, split="all")
    return g[g["model"] == model]


def feature_selection_report(run: str) -> pd.DataFrame:
    rows = []
    ev = load_events()
    for _, e in ev.iterrows():
        f = Paths().run_dir(run) / "autoencoder" / f"{int(e['event_id'])}_meta.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        reasons = Counter(r.split(" (")[0] for r in m.get("dropped", {}).values())
        rows.append({"farm": e["farm"], "event_id": int(e["event_id"]), "n_features": len(m["features"]),
                     "n_context": len(m["context"]), "n_targets": len(m["targets"]), **reasons})
    return pd.DataFrame(rows).fillna(0)


def run_ablation(run: str = "main", workers: int | None = None) -> None:
    d = Paths().run_dir(run)
    a = anonymization(run, workers)
    a.to_csv(d / "ablation_anonymization.csv", index=False)
    print("\n== Anonymisation (autoencodeur)\n", a[["model", "split", "care", "coverage", "accuracy",
                                                    "reliability", "earliness"]].round(3).to_string(index=False))
    summ = pd.read_csv(d / "care_summary.csv")
    dev = summ[summ["split"] == "dev"].sort_values("care", ascending=False)
    best = str(dev.iloc[0]["model"]) if not dev.empty else "ensemble"
    s = sensitivity(run, best)
    s.to_csv(d / "ablation_sensitivity.csv", index=False)
    print(f"\n== Sensibilite ({best})\n", s[["threshold_quantile", "criticality_threshold", "care", "accuracy",
                                            "detected_anomalies", "false_alarm_events",
                                            "mean_lead_time_days"]].round(3).to_string(index=False))
    fs = feature_selection_report(run)
    fs.to_csv(d / "feature_selection.csv", index=False)
    print("\n== Variables retenues par parc (moyenne)\n", fs.groupby("farm").mean(numeric_only=True)
          .drop(columns="event_id").round(1).to_string())
