"""Interface en ligne de commande : python -m windcare <commande>

  download    telecharge le dataset (Zenodo, v6, 5,5 Go)
  ingest      zip -> parquet (moyennes uniquement) + metadonnees
  run         entraine les modeles NBM sur chaque evenement et sauvegarde les residus
  tune        choisit les parametres de detection sur les evenements "dev"
  evaluate    score CARE par modele (dev / test / tous)
  ablation    effet de l'anonymisation (autoencodeur domain vs blind) et sensibilite des seuils
  figures     figures du rapport (reports/figures)
  load-db     charge mesures, scores et alertes dans la base (PostgreSQL ou SQLite)
  serve       lance l'API FastAPI + l'interface web
  track       enregistre un run deja calcule dans MLflow (entrainement, reglage, evaluation, ablations)
  mlflow-ui   ouvre l'interface MLflow (http://127.0.0.1:5000)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import runpy
import sys

import pandas as pd

from windcare.config import ROOT, Paths, load_config

ALL_MODELS = ["ridge", "lgbm", "autoencoder", "lstm"]


def best_overrides(run: str) -> dict:
    f = Paths().run_dir(run) / "best_detection.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _track(a, stage: str, **kw) -> None:
    """Suivi MLflow automatique apres une commande (desactivable : --no-track ou tracking.enabled)."""
    if getattr(a, "no_track", False):
        return
    from windcare.tracking import auto
    auto(a.run, stage, **kw)


def cmd_download(a):
    sys.argv = ["download_dataset.py"]
    runpy.run_path(str(ROOT / "scripts" / "download_dataset.py"), run_name="__main__")


def cmd_ingest(a):
    from windcare.data.ingest import ingest
    s = ingest(tuple(a.farms), overwrite=a.overwrite)
    print(s.groupby(["farm", "event_label"]).size().unstack())


def cmd_run(a):
    from windcare.pipeline import run_all
    df = run_all(a.models, run=a.run, mode=a.mode, farms=a.farms, events=a.events, workers=a.workers,
                 force=a.force)
    errors = df[df.get("error").notna()] if "error" in df else []
    print(f"{len(df)} evenements traites, {len(errors)} erreurs")
    for e in (errors.itertuples() if len(errors) else []):
        print(e.event_id, e.error)
    mode = a.mode or load_config()["preprocessing"]["mode"]
    _track(a, "training", models=[m if mode == "domain" else f"{m}_{mode}" for m in a.models])


def cmd_tune(a):
    from windcare.evaluation.evaluate import grid_search
    grid = {
        "residual_window": [1, 36, 144, 288, 576, 1008],
        "aggregation": ["rms", "max", "topk"],
        "threshold_quantile": [0.95, 0.98, 0.99, 0.995, 0.999],
    }
    models = [m for m in a.models]
    g = grid_search(a.run, models, grid, split="dev")
    d = Paths().run_dir(a.run)
    g.to_csv(d / "grid_dev.csv", index=False)
    best = {}
    for m, sub in g.groupby("model"):
        top = sub.sort_values("care", ascending=False).iloc[0]
        best[m] = {k: (top[k].item() if hasattr(top[k], "item") else top[k]) for k in grid}
    # parametres communs = meilleure combinaison moyenne sur les modeles (utilises par defaut)
    mean = g.groupby(list(grid))["care"].mean().sort_values(ascending=False)
    common = dict(zip(grid, [v.item() if hasattr(v, "item") else v for v in mean.index[0]]))
    out = {"common": common, "per_model": best}
    (d / "best_detection.json").write_text(json.dumps(out, indent=2))
    cols = ["model", *grid, "care", "coverage", "accuracy", "reliability", "earliness"]
    print(g.groupby("model").head(1)[cols].round(3).to_string(index=False))
    print("parametres communs :", common)
    _track(a, "tuning")


def _cfg_for(run: str, model: str | None = None) -> dict:
    b = best_overrides(run)
    det = (b.get("per_model", {}).get(model.replace("_blind", "")) if model else None) or b.get("common") or {}
    return load_config({"detection": det})


def cmd_evaluate(a):
    from windcare.evaluation.evaluate import available_models, evaluate_run
    models = a.models or available_models(a.run)
    if a.per_model:
        sums, dets = [], []
        for m in models + (["ensemble"] if "ensemble" not in models else []):
            s, d = evaluate_run(a.run, [m] if m != "ensemble" else [*ALL_MODELS, "ensemble"],
                                cfg=_cfg_for(a.run, m), save=False)
            sums.append(s[s["model"] == m]); dets.append(d[d["model"] == m])
        summary, detail = pd.concat(sums), pd.concat(dets)
        d = Paths().run_dir(a.run)
        summary.to_csv(d / "care_summary.csv", index=False)
        detail.to_csv(d / "care_events.csv", index=False)
    else:
        summary, detail = evaluate_run(a.run, models, cfg=_cfg_for(a.run))
    cols = ["model", "split", "care", "coverage", "accuracy", "reliability", "earliness", "detected_anomalies",
            "n_anomalies", "false_alarm_events", "n_normal", "mean_lead_time_days", "false_alarms_per_turbine_year"]
    pd.set_option("display.width", 250)
    print(summary.sort_values(["split", "care"], ascending=[True, False])[cols].round(3).to_string(index=False))
    _track(a, "evaluation")


def cmd_ablation(a):
    from windcare.ablation import run_ablation
    run_ablation(a.run, workers=a.workers)
    _track(a, "training", models=["autoencoder_blind"])
    _track(a, "ablation")


def cmd_figures(a):
    from windcare.reporting.figures import make_all
    make_all(a.run)
    _track(a, "report")


def cmd_load_db(a):
    from api.db import load_database
    load_database(a.run, events=a.events, model=a.model)


def cmd_serve(a):
    import uvicorn
    uvicorn.run("api.main:app", host=a.host, port=a.port, reload=False)


def cmd_track(a):
    from windcare.tracking import STAGES, Tracker, tracking_uri
    tr = Tracker(a.run)
    for stage in a.stages or STAGES:
        print(f"{stage:<11} {tr.log(stage):>4} runs")
    print(f"experience MLflow '{tr.experiment}' -> {tracking_uri()}")
    print("interface : python -m windcare mlflow-ui")


def cmd_mlflow_ui(a):
    import subprocess
    from windcare.tracking import tracking_uri
    uri = tracking_uri()
    print(f"MLflow : http://{a.host}:{a.port}  (base {uri})")
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    subprocess.run([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri,
                    "--host", a.host, "--port", str(a.port)], env=env, check=False)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(prog="windcare", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download").set_defaults(fn=cmd_download)

    s = sub.add_parser("ingest"); s.set_defaults(fn=cmd_ingest)
    s.add_argument("--farms", nargs="+", default=["A", "B", "C"]); s.add_argument("--overwrite", action="store_true")

    s = sub.add_parser("run"); s.set_defaults(fn=cmd_run)
    s.add_argument("--no-track", action="store_true", help="pas d'enregistrement MLflow")
    s.add_argument("--models", nargs="+", default=ALL_MODELS); s.add_argument("--run", default="main")
    s.add_argument("--mode", choices=["domain", "blind"]); s.add_argument("--farms", nargs="+")
    s.add_argument("--events", nargs="+", type=int); s.add_argument("--workers", type=int)
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("tune"); s.set_defaults(fn=cmd_tune)
    s.add_argument("--no-track", action="store_true", help="pas d'enregistrement MLflow")
    s.add_argument("--run", default="main"); s.add_argument("--models", nargs="+", default=ALL_MODELS)

    s = sub.add_parser("evaluate"); s.set_defaults(fn=cmd_evaluate)
    s.add_argument("--no-track", action="store_true", help="pas d'enregistrement MLflow")
    s.add_argument("--run", default="main"); s.add_argument("--models", nargs="+")
    s.add_argument("--per-model", action="store_true", help="parametres de detection choisis par modele (tune)")

    s = sub.add_parser("ablation"); s.set_defaults(fn=cmd_ablation)
    s.add_argument("--no-track", action="store_true", help="pas d'enregistrement MLflow")
    s.add_argument("--run", default="main"); s.add_argument("--workers", type=int)

    s = sub.add_parser("figures"); s.set_defaults(fn=cmd_figures)
    s.add_argument("--no-track", action="store_true", help="pas d'enregistrement MLflow"); s.add_argument("--run", default="main")

    s = sub.add_parser("load-db"); s.set_defaults(fn=cmd_load_db)
    s.add_argument("--run", default="main"); s.add_argument("--events", nargs="+", type=int)
    s.add_argument("--model", default=None)

    s = sub.add_parser("track"); s.set_defaults(fn=cmd_track)
    s.add_argument("--run", default="main")
    s.add_argument("--stages", nargs="+", choices=["training", "tuning", "evaluation", "ablation", "report"])

    s = sub.add_parser("mlflow-ui"); s.set_defaults(fn=cmd_mlflow_ui)
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=5000)

    s = sub.add_parser("serve"); s.set_defaults(fn=cmd_serve)
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
