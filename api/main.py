"""API FastAPI : scoring par turbine, frises, alertes, rejeu en flux (SSE), export PDF.

Lancement : python -m windcare serve   (ou uvicorn api.main:app)
Documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from api import db, service
from windcare import __version__
from windcare.config import ROOT
from windcare.data.loader import load_catalog
from windcare.models import MODEL_LABELS

RUN = os.environ.get("WINDCARE_RUN", "main")
WEB = ROOT / "web"

app = FastAPI(title="WindCARE API", version=__version__,
              description="Detection precoce de defauts d'eoliennes (CARE to Compare) - modeles de comportement normal")


def _model(model: str | None) -> str:
    m = model or service.default_model(RUN)
    if m not in service.models(RUN):
        raise HTTPException(404, f"modele inconnu : {m}")
    return m


@app.get("/api/health")
def health():
    return {"status": "ok", "run": RUN, "database": db.database_url().split("://")[0],
            "database_ready": db.db_available(), "models": service.models(RUN)}


@app.get("/api/models")
def models():
    res = service.results_table(RUN)
    out = []
    for m in service.models(RUN):
        row = {"model": m, "label": MODEL_LABELS.get(m, m)}
        if res is not None:
            for split in ("dev", "test", "all"):
                r = res[(res["model"] == m) & (res["split"] == split)]
                if not r.empty and pd.notna(r["care"].iloc[0]):
                    row[f"care_{split}"] = float(r["care"].iloc[0])
        out.append(row)
    return {"default": service.default_model(RUN), "models": out}


@app.get("/api/results")
def results():
    res = service.results_table(RUN)
    if res is None:
        raise HTTPException(404, "aucun resultat : lancer `python -m windcare evaluate`")
    res = res.replace({np.nan: None})
    res["label"] = res["model"].map(lambda m: MODEL_LABELS.get(m, m))
    return {"summary": res.to_dict("records")}


@app.get("/api/results/events")
def results_events():
    det = service.events_detail(RUN)
    if det is None:
        raise HTTPException(404, "aucun resultat")
    cols = ["model", "split", "event_id", "event_label", "farm", "detected", "lead_time_days", "description"]
    return {"events": det[[c for c in cols if c in det.columns]].replace({np.nan: None}).to_dict("records")}


@app.get("/api/events")
def events(model: str | None = None):
    m = _model(model)
    return {"model": m, "events": service.list_events(RUN, m)}


@app.get("/api/events/{event_id}/timeline")
def timeline(event_id: int, model: str | None = None):
    tl = service.timeline(RUN, _model(model), event_id)
    if tl is None:
        raise HTTPException(404, "pas de scores pour cet evenement")
    return tl


@app.get("/api/events/{event_id}/sensors")
def sensors(event_id: int, model: str | None = None, end_step: int | None = None, window: int = 144, k: int = 10):
    return service.top_sensors(RUN, _model(model), event_id, end_step, window, k)


@app.get("/api/events/{event_id}/sensor-series")
def sensor_series(event_id: int, features: str = Query(..., description="capteurs separes par des virgules"),
                  model: str | None = None):
    return service.sensor_series(RUN, _model(model), event_id, [f for f in features.split(",") if f])


@app.get("/api/events/{event_id}/report.pdf")
def report(event_id: int, model: str | None = None):
    from api.report import event_report_pdf
    pdf = event_report_pdf(RUN, _model(model), event_id)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="windcare_evenement_{event_id}.pdf"'})


@app.get("/api/events/{event_id}/replay")
async def replay(event_id: int, model: str | None = None, rows_per_tick: int = Query(6, ge=1, le=144),
                 delay: float = Query(0.15, ge=0, le=5)):
    """Rejoue la periode de prediction comme un flux SCADA (Server-Sent Events).
    Chaque message `tick` contient les nouveaux points scores ; un message `alert` est emis
    quand la criticite atteint le seuil."""
    m = _model(model)
    meas = await asyncio.to_thread(db.read_measurements, event_id)
    try:
        rp = await asyncio.to_thread(service.StreamReplayer, RUN, m, event_id, meas)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    db.clear_live(event_id, m)

    async def gen():
        yield {"event": "start", "data": json.dumps({"total": rp.total, "threshold": rp.threshold,
                                                     "criticality_threshold": rp.ct,
                                                     "source": "base de donnees" if meas is not None else "parquet"})}
        while True:
            out = await asyncio.to_thread(rp.step, rows_per_tick)
            if out is None:
                break
            alert = out["alert"]
            await asyncio.to_thread(db.save_live, event_id, m, [
                {**r, "ts": pd.Timestamp(r["ts"]).to_pydatetime(), "threshold": rp.threshold} for r in out["rows"]],
                {**alert, "raised_at": pd.Timestamp(alert["raised_at"]).to_pydatetime()} if alert else None)
            yield {"event": "tick", "data": json.dumps({"rows": out["rows"], "progress": out["progress"]})}
            if alert:
                yield {"event": "alert", "data": json.dumps(alert)}
            if delay:
                await asyncio.sleep(delay)
        yield {"event": "end", "data": "{}"}

    return EventSourceResponse(gen())


@app.get("/api/alerts")
def alerts(limit: int = 100):
    return {"alerts": db.list_alerts(limit)}


@app.post("/api/events/{event_id}/score")
async def score_upload(event_id: int, file: UploadFile = File(...), model: str | None = None):
    """Import des donnees d'une turbine : CSV au format CARE (separateur ';', colonnes time_stamp,
    status_type_id et capteurs Avg, avec ou sans suffixe _avg). Le modele appris pour la turbine de
    l'evenement `event_id` calcule le score dans le temps, la criticite et l'alerte. Prevoir au moins
    deux jours d'historique en tete de fichier (amorcage des moyennes glissantes)."""
    m = _model(model)
    raw = await file.read()
    try:
        df = await asyncio.to_thread(service.read_scada_csv, raw)
        return await asyncio.to_thread(service.score_dataframe, RUN, m, event_id, df)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        raise HTTPException(422, str(exc))


@app.get("/api/events/{event_id}/sample.csv")
def sample_csv(event_id: int, history_days: float = Query(5.0, ge=2, le=30)):
    """Fichier d'exemple pour l'import : fin de l'apprentissage + periode surveillee de l'evenement."""
    csv = service.sample_csv(event_id, history_days)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="scada_turbine_evenement_{event_id}.csv"'})


@app.get("/api/catalog/{farm}")
def catalog(farm: str):
    if farm not in ("A", "B", "C"):
        raise HTTPException(404)
    return {"sensors": load_catalog(farm).replace({np.nan: None}).to_dict("records")}


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html")
