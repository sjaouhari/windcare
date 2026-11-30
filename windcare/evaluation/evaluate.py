"""Evaluation : score CARE par modele, delai d'alerte, fausses alertes, combinaison de scores,
recherche des parametres de detection sur un jeu de developpement d'evenements.

Protocole (validation par evenement) : les 95 evenements sont repartis en deux moities
stratifiees (parc x type). Les parametres de detection (lissage, agregation, quantile) sont
choisis sur la moitie "dev" ; le score rapporte est celui de la moitie "test", jamais utilisee
pour un choix. Le score sur les 95 evenements est donne en complement.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from windcare.config import Paths, load_config
from windcare.data.loader import load_events
from windcare.detection import Scorer, add_alarm_columns, alarm_episodes
from windcare.evaluation.care import CAREScore

STEP_H = 10 / 60  # un pas = 10 minutes
META_COLS = ["time_stamp", "status_type_id", "is_val", "is_pred"]


def _run_dir(run: str) -> Path:
    return Paths().run_dir(run)


def available_models(run: str) -> list[str]:
    d = _run_dir(run)
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir() and any(p.glob("*_z.parquet")))


def load_z(run: str, model: str, event_id: int) -> pd.DataFrame:
    return pd.read_parquet(_run_dir(run) / model / f"{event_id}_z.parquet").set_index("id")


def split_events(seed: int = 0) -> pd.DataFrame:
    """Repartition dev/test stratifiee par parc et par type d'evenement (fixe, reproductible)."""
    ev = load_events()[["farm", "event_id", "event_label"]].copy()
    rng = np.random.default_rng(seed)
    ev["split"] = "test"
    for _, g in ev.groupby(["farm", "event_label"]):
        ids = rng.permutation(g.index.to_numpy())
        ev.loc[ids[: (len(ids) + 1) // 2], "split"] = "dev"
    return ev


# ---------------------------------------------------------------------- scores
def scores_from_z(zdf: pd.DataFrame, det_cfg: dict) -> tuple[pd.DataFrame, float]:
    sc = Scorer(det_cfg)
    Z = zdf.drop(columns=META_COLS)
    score = sc.score(Z)
    thr = sc.fit_threshold(score, zdf["is_val"].to_numpy())
    out = zdf[META_COLS].copy()
    out["score"] = score.astype(np.float32)
    return out, thr


def ensemble_from_scores(parts: list[tuple[pd.DataFrame, float]], det_cfg: dict) -> tuple[pd.DataFrame, float]:
    """Moyenne des scores normalises par le seuil de chaque membre (1 = seuil du membre)."""
    base = parts[0][0][META_COLS].copy()
    base["score"] = np.mean([s["score"].to_numpy() / thr for s, thr in parts], axis=0).astype(np.float32)
    thr = float(np.quantile(base.loc[base["is_val"], "score"], det_cfg["threshold_quantile"]))
    return base, thr


def event_scores(run: str, model: str, event_id: int, cfg: dict) -> tuple[pd.DataFrame, float]:
    det = cfg["detection"]
    if model == "ensemble":
        return ensemble_from_scores([scores_from_z(load_z(run, m, event_id), det)
                                     for m in cfg["models"]["ensemble"]["members"]], det)
    return scores_from_z(load_z(run, model, event_id), det)


def ensemble_contributions(run: str, members: list[str], event_id: int) -> pd.DataFrame:
    """Residus 'equivalents' du score combine : chaque membre pese autant."""
    zc = None
    for m in members:
        z = load_z(run, m, event_id).drop(columns=META_COLS)
        c = (z.astype(np.float64) ** 2) / max(1, z.shape[1]) / len(members)
        zc = c if zc is None else zc.add(c, fill_value=0)
    return np.sqrt(zc).astype(np.float32)


# ---------------------------------------------------------------------- evaluation par evenement
def evaluate_event_scores(ev: pd.Series, scores: pd.DataFrame, thr: float, cfg: dict) -> dict:
    ns = cfg["data"]["normal_status"]
    ct = cfg["detection"]["criticality_threshold"]
    s = scores[scores["is_pred"]]
    normal = s["status_type_id"].isin(ns)
    ignore = bool(cfg["evaluation"]["ignore_status_farm_a_anomalies"] and ev["farm"] == "A"
                  and ev["event_label"] == "anomaly")
    care = CAREScore.from_config(cfg)
    r = care.evaluate_event(int(ev["event_id"]), ev["event_label"], int(ev["event_start_id"]),
                            int(ev["event_end_id"]), s["score"] > thr, normal, ignore_normal_index=ignore)
    s2 = add_alarm_columns(s, thr, normal, ct, ignore_status=ignore)
    episodes = alarm_episodes(s2["criticality"].to_numpy(), ct)
    first = r.first_detection_id
    lead_h = (ev["event_end_id"] - first) * STEP_H if not np.isnan(first) else np.nan
    return {
        **r.__dict__, "farm": ev["farm"], "asset_id": int(ev["asset_id"]),
        "lead_time_h": lead_h, "lead_time_days": lead_h / 24 if lead_h == lead_h else np.nan,
        "n_alarm_episodes": len(episodes), "pred_days": len(s) / 144, "threshold": thr,
    }


def summarize(table: pd.DataFrame, cfg: dict) -> dict:
    care = CAREScore.from_config(cfg)
    t = table.copy()
    t["detected"] = t["max_criticality"] >= cfg["detection"]["criticality_threshold"]
    if t["event_label"].nunique() < 2:  # CARE non defini sans les deux types d'evenements
        out = {"care": np.nan, **care.components(t)}
    else:
        out = care.summary(t)
    an = t["event_label"] == "anomaly"
    out["detected_anomalies"] = int(t.loc[an, "detected"].sum()); out["n_anomalies"] = int(an.sum())
    out["false_alarm_events"] = int(t.loc[~an, "detected"].sum()); out["n_normal"] = int((~an).sum())
    det = an & t["detected"]
    out["mean_lead_time_days"] = float(t.loc[det, "lead_time_days"].mean()) if det.any() else np.nan
    out["median_lead_time_days"] = float(t.loc[det, "lead_time_days"].median()) if det.any() else np.nan
    years = t.loc[~an, "pred_days"].sum() / 365.25
    out["false_alarms_per_turbine_year"] = float(t.loc[~an, "n_alarm_episodes"].sum() / years) if years else np.nan
    out["point_fpr_normal"] = 1 - out["accuracy"]
    for farm, sub in t.groupby("farm"):
        if sub["event_label"].nunique() == 2:
            out[f"care_{farm}"] = care.score(sub)
    return out


def evaluate_run(run: str = "main", models: list[str] | None = None, cfg: dict | None = None,
                 save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evalue chaque modele (et la combinaison) avec les parametres de detection de la config."""
    cfg = cfg or load_config()
    models = models or available_models(run)
    members = cfg["models"]["ensemble"]["members"]
    if "ensemble" not in models and all(m in models for m in members):
        models = models + ["ensemble"]
    events = load_events().merge(split_events()[["event_id", "split"]], on="event_id")
    rows = []
    for _, ev in events.iterrows():
        eid = int(ev["event_id"])
        cache: dict[str, tuple[pd.DataFrame, float]] = {}
        for m in models:
            if m == "ensemble":
                if not all(x in cache for x in members):
                    continue
                cache[m] = ensemble_from_scores([cache[x] for x in members], cfg["detection"])
            else:
                f = _run_dir(run) / m / f"{eid}_z.parquet"
                if not f.exists():
                    continue
                cache[m] = scores_from_z(load_z(run, m, eid), cfg["detection"])
            rows.append({"model": m, "split": ev["split"], "description": ev["event_description"],
                         **evaluate_event_scores(ev, *cache[m], cfg)})
    detail = pd.DataFrame(rows)
    sums = []
    for (m, split), sub in [((m, "all"), g) for m, g in detail.groupby("model")] + \
                           [(k, g) for k, g in detail.groupby(["model", "split"])]:
        sums.append({"model": m, "split": split, "n_events": len(sub), **summarize(sub, cfg)})
    summary = pd.DataFrame(sums).sort_values(["split", "care"], ascending=[True, False])
    if save:
        d = _run_dir(run)
        summary.to_csv(d / "care_summary.csv", index=False)
        detail.to_csv(d / "care_events.csv", index=False)
    return summary, detail


# ---------------------------------------------------------------------- recherche de parametres
def grid_search(run: str, models: list[str], grid: dict[str, list], split: str = "dev",
                cfg: dict | None = None) -> pd.DataFrame:
    """Evalue chaque combinaison de parametres de detection sur les evenements du split donne."""
    cfg = cfg or load_config()
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    events = load_events().merge(split_events()[["event_id", "split"]], on="event_id")
    if split != "all":
        events = events[events["split"] == split]
    members = cfg["models"]["ensemble"]["members"]
    rows = []
    for _, ev in events.iterrows():
        eid = int(ev["event_id"])
        zs = {m: load_z(run, m, eid) for m in models if (_run_dir(run) / m / f"{eid}_z.parquet").exists()}
        for ci, combo in enumerate(combos):
            c = load_config({"detection": combo})
            cache = {m: scores_from_z(z, c["detection"]) for m, z in zs.items()}
            if all(m in cache for m in members):
                cache["ensemble"] = ensemble_from_scores([cache[m] for m in members], c["detection"])
            for m, (s, thr) in cache.items():
                rows.append({"model": m, "combo": ci, **combo, **evaluate_event_scores(ev, s, thr, c)})
    detail = pd.DataFrame(rows)
    out = []
    for (m, ci), sub in detail.groupby(["model", "combo"]):
        out.append({"model": m, **combos[ci], **summarize(sub, load_config({"detection": combos[ci]}))})
    return pd.DataFrame(out).sort_values("care", ascending=False)


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
