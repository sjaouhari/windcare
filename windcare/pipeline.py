"""Pipeline par evenement : pretraitement -> entrainement sur le normal -> score -> sauvegarde.

Protocole CARE : chaque jeu de donnees contient sa propre periode d'entrainement (train) et sa
periode de prediction (prediction). On entraine uniquement sur les points d'entrainement en
fonctionnement normal (statuts 0 et 2). Les 20 % les plus recents de l'entrainement servent de
validation (separation temporelle) pour normaliser les residus et fixer le seuil. Aucune
etiquette d'evenement n'est utilisee pour l'apprentissage ni pour le seuil.
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from windcare.config import Paths, load_config
from windcare.data.loader import load_catalog, load_event, load_events
from windcare.detection import AnomalyDetector
from windcare.models import build_model
from windcare.preprocessing import Preprocessor

log = logging.getLogger(__name__)


def split_masks(ev, cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """fit = debut de l'entrainement (normal) ; val = fin de l'entrainement (normal) ;
    pred = periode de prediction ; keep = de debut de validation a la fin (serie contigue sauvegardee)."""
    df = ev.df
    normal = ev.normal_mask(cfg["data"]["normal_status"]).to_numpy()
    is_train = df["is_train"].to_numpy()
    train_pos = np.flatnonzero(is_train)
    cut = train_pos[int(len(train_pos) * (1 - cfg["preprocessing"]["val_fraction"]))]
    pos = np.arange(len(df))
    fit_mask = is_train & normal & (pos < cut)
    val_mask = is_train & normal & (pos >= cut)
    return fit_mask, val_mask, ~is_train, pos >= cut


def model_dir(run: str, model: str, cfg: dict | None = None) -> Path:
    d = Paths(cfg).run_dir(run) / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_event(event_id: int, models: list[str], run: str = "main", mode: str | None = None,
              overrides: dict | None = None, save_artifacts: bool = True, force: bool = False) -> dict:
    cfg = load_config(overrides)
    import torch
    torch.set_num_threads(cfg["runtime"]["torch_threads"])
    mode = mode or cfg["preprocessing"]["mode"]

    folder = lambda m: m if mode == "domain" else f"{m}_{mode}"  # noqa: E731
    todo = [m for m in models if force or not (model_dir(run, folder(m), cfg) / f"{event_id}_z.parquet").exists()]
    if not todo:
        return {"event_id": event_id, "skipped": True}

    t0 = time.time()
    ev = load_event(event_id)
    fit_mask, val_mask, pred_mask, keep = split_masks(ev, cfg)
    catalog = load_catalog(ev.farm)
    pre = Preprocessor(cfg, catalog, mode=mode).fit(ev.df[fit_mask], ev.sensors)
    X = pre.transform(ev.df)
    head = pd.DataFrame({"id": ev.df.index[keep].to_numpy(), "time_stamp": ev.df["time_stamp"].to_numpy()[keep],
                         "status_type_id": ev.df["status_type_id"].to_numpy()[keep],
                         "is_val": val_mask[keep], "is_pred": pred_mask[keep]})
    info = {"event_id": event_id, "farm": ev.farm, "n_features": len(pre.spec.features),
            "n_context": len(pre.spec.context), "n_targets": len(pre.spec.targets),
            "n_fit": int(fit_mask.sum()), "n_val": int(val_mask.sum()), "n_pred": int(pred_mask.sum()),
            "prep_s": round(time.time() - t0, 1), "models": {}}

    for name in todo:
        t1 = time.time()
        model = build_model(name, cfg)
        if model.needs_domain and (not pre.spec.context or not pre.spec.targets):
            log.warning("evenement %s : %s ignore (pas de contexte/cible en mode %s)", event_id, name, mode)
            continue
        det = AnomalyDetector(model, pre).fit(X, fit_mask, val_mask)
        Z = det.z(X)[keep].reset_index(drop=True)
        d = model_dir(run, folder(name), cfg)
        pd.concat([head, Z], axis=1).to_parquet(d / f"{event_id}_z.parquet", index=False, compression="zstd")
        meta = {"monitored": model.monitored, "mode": mode,
                "features": pre.spec.features, "context": pre.spec.context, "targets": pre.spec.targets,
                "dropped": pre.spec.dropped,
                "train_s": round(time.time() - t1, 1), "history": getattr(model, "history", None)}
        (d / f"{event_id}_meta.json").write_text(json.dumps(meta, default=float))
        if save_artifacts:
            joblib.dump(det, d / f"{event_id}_detector.joblib", compress=3)
        info["models"][folder(name)] = meta["train_s"]
    info["total_s"] = round(time.time() - t0, 1)
    return info


def _worker(args):
    eid, models, run, mode, overrides, force = args
    try:
        return run_event(eid, models, run, mode, overrides, force=force)
    except Exception as exc:  # on ne bloque pas les autres evenements
        return {"event_id": eid, "error": f"{exc}\n{traceback.format_exc()}"}


def run_all(models: list[str], run: str = "main", mode: str | None = None, farms: list[str] | None = None,
            events: list[int] | None = None, workers: int | None = None, overrides: dict | None = None,
            force: bool = False) -> pd.DataFrame:
    cfg = load_config(overrides)
    ev = load_events()
    if farms:
        ev = ev[ev["farm"].isin(farms)]
    if events:
        ev = ev[ev["event_id"].isin(events)]
    # les gros evenements (parc C) d'abord pour equilibrer la charge
    ids = ev.sort_values("farm", ascending=False)["event_id"].astype(int).tolist()
    workers = workers or cfg["runtime"]["workers"]
    jobs = [(i, models, run, mode, overrides, force) for i in ids]
    results = []
    t0 = time.time()
    if workers <= 1:
        it = map(_worker, jobs)
        for k, r in enumerate(it, 1):
            results.append(r); _log_progress(r, k, len(jobs), t0)
    else:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(_worker, j) for j in jobs]
            for k, f in enumerate(as_completed(futs), 1):
                r = f.result(); results.append(r); _log_progress(r, k, len(jobs), t0)
    df = pd.DataFrame(results)
    out = Paths(cfg).run_dir(run)
    out.mkdir(parents=True, exist_ok=True)
    df.to_json(out / f"run_log_{int(time.time())}.json", orient="records", indent=1, default_handler=str)
    return df


def _log_progress(r: dict, k: int, n: int, t0: float) -> None:
    if "error" in r:
        log.error("[%d/%d] evenement %s ERREUR : %s", k, n, r["event_id"], r["error"].splitlines()[0])
    elif r.get("skipped"):
        log.info("[%d/%d] evenement %s deja calcule", k, n, r["event_id"])
    else:
        log.info("[%d/%d] evenement %s (parc %s, %d variables) %s  %.0fs  (ecoule %.1f min)", k, n, r["event_id"],
                 r["farm"], r["n_features"], r["models"], r["total_s"], (time.time() - t0) / 60)
