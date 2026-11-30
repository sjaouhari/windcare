"""Base de donnees : PostgreSQL (+ TimescaleDB si disponible), ou SQLite en local.

DATABASE_URL=postgresql+psycopg://windcare:windcare@localhost:5432/windcare  (docker compose)
Par defaut : sqlite:///data/windcare.db
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, Integer, MetaData, String, Table, Text,
                        create_engine, delete, select, text)
from sqlalchemy.engine import Engine

from windcare.config import ROOT

log = logging.getLogger(__name__)

metadata = MetaData()

events_t = Table(
    "events", metadata,
    Column("event_id", Integer, primary_key=True), Column("farm", String(1)), Column("asset_id", Integer),
    Column("event_label", String(10)), Column("event_start", DateTime), Column("event_end", DateTime),
    Column("event_start_id", Integer), Column("event_end_id", Integer), Column("event_description", Text),
    Column("split", String(5)),
)
sensors_t = Table(
    "sensors", metadata,
    Column("farm", String(1), primary_key=True), Column("sensor_name", String(40), primary_key=True),
    Column("description", Text), Column("unit", String(20)), Column("role", String(20)),
    Column("subsystem", String(20)), Column("subsystem_label", Text),
)
measurements_t = Table(
    "measurements", metadata,
    Column("ts", DateTime, nullable=False, index=True), Column("event_id", Integer, index=True),
    Column("step_id", Integer), Column("status_type_id", Integer), Column("is_train", Boolean),
    Column("values", JSON),
)
scores_t = Table(
    "scores", metadata,
    Column("ts", DateTime, nullable=False, index=True), Column("event_id", Integer, index=True),
    Column("model", String(30), index=True), Column("step_id", Integer), Column("score", Float),
    Column("threshold", Float), Column("anomaly", Boolean), Column("criticality", Integer),
    Column("alarm", Boolean), Column("status_normal", Boolean), Column("source", String(10)),
)
alerts_t = Table(
    "alerts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True), Column("event_id", Integer, index=True),
    Column("model", String(30)), Column("raised_at", DateTime), Column("step_id", Integer),
    Column("criticality", Integer), Column("lead_time_h", Float), Column("top_sensors", JSON),
    Column("source", String(10)),
)
results_t = Table(
    "model_results", metadata,
    Column("model", String(30), primary_key=True), Column("split", String(5), primary_key=True),
    Column("care", Float), Column("coverage", Float), Column("accuracy", Float), Column("reliability", Float),
    Column("earliness", Float), Column("detected_anomalies", Integer), Column("n_anomalies", Integer),
    Column("false_alarm_events", Integer), Column("n_normal", Integer), Column("mean_lead_time_days", Float),
    Column("false_alarms_per_turbine_year", Float),
)


def database_url() -> str:
    return os.environ.get("DATABASE_URL", f"sqlite:///{(ROOT / 'data' / 'windcare.db').as_posix()}")


_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(database_url(), pool_pre_ping=True)
    return _engine


def init_db(engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as con:
            try:
                con.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
                for t in ("measurements", "scores"):
                    con.execute(text(f"SELECT create_hypertable('{t}', 'ts', if_not_exists => TRUE, "
                                     "migrate_data => TRUE)"))
                log.info("TimescaleDB active (hypertables measurements, scores)")
            except Exception as exc:  # PostgreSQL sans TimescaleDB : tables classiques
                log.warning("TimescaleDB indisponible (%s), tables PostgreSQL classiques", exc)


def db_available() -> bool:
    try:
        with get_engine().connect() as con:
            con.execute(select(events_t.c.event_id).limit(1))
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------- chargement
def _replace(con, table: Table, df: pd.DataFrame, where=None, chunk: int = 5000) -> None:
    con.execute(delete(table).where(where) if where is not None else delete(table))
    records = df.replace({np.nan: None}).to_dict("records")
    for i in range(0, len(records), chunk):
        con.execute(table.insert(), records[i:i + chunk])


def demo_events(run: str, per_farm: int = 3) -> list[int]:
    """Selection de demonstration : pannes detectees le plus tot + une periode normale, par parc."""
    from api import service
    det = service.events_detail(run)
    if det is None:
        return []
    m = service.default_model(run)
    d = det[det["model"] == m]
    out = []
    for _, g in d.groupby("farm"):
        an = g[(g["event_label"] == "anomaly") & g["detected"]].sort_values("lead_time_days", ascending=False)
        out += an["event_id"].head(per_farm).tolist() + g[g["event_label"] == "normal"]["event_id"].head(1).tolist()
    return [int(x) for x in out]


def load_database(run: str = "main", events: list[int] | None = None, model: str | None = None,
                  history_rows: int = 800, measurements_for: list[int] | None = None) -> None:
    """Charge evenements, capteurs, resultats, scores batch (tous modeles) et alertes pour les evenements
    demandes (defaut : tous), et les mesures brutes de la periode de prediction (+ `history_rows` pas
    d'historique) pour `measurements_for` (defaut : selection de demonstration ; les autres evenements
    sont rejoues depuis les fichiers parquet)."""
    from api import service
    from windcare.data.loader import load_catalog, load_event, load_events
    from windcare.evaluation.evaluate import split_events

    engine = get_engine()
    init_db(engine)
    ev = load_events().merge(split_events()[["event_id", "split"]], on="event_id")
    ids = events or ev["event_id"].astype(int).tolist()
    with engine.begin() as con:
        cols = [c.name for c in events_t.columns]
        _replace(con, events_t, ev[cols])
        cat = pd.concat([load_catalog(f).assign(farm=f) for f in ("A", "B", "C")])
        _replace(con, sensors_t, cat[[c.name for c in sensors_t.columns]])
        res = service.results_table(run)
        if res is not None:
            _replace(con, results_t, res[[c.name for c in results_t.columns if c.name in res.columns]])
    models = [model] if model else service.models(run)
    meas_ids = set(measurements_for if measurements_for is not None else (events or demo_events(run)))
    for k, eid in enumerate(ids, 1):
        meas = pd.DataFrame()
        if eid in meas_ids:
            e = load_event(eid)
            pred_pos = np.flatnonzero(~e.df["is_train"].to_numpy())
            part = e.df.iloc[max(0, pred_pos[0] - history_rows):]
            meas = pd.DataFrame({
                "ts": part["time_stamp"].to_numpy(), "event_id": eid, "step_id": part["id"].to_numpy(),
                "status_type_id": part["status_type_id"].to_numpy(), "is_train": part["is_train"].to_numpy(),
                "values": [json.dumps({k2: (None if v != v else round(float(v), 4)) for k2, v in r.items()})
                           for r in part[e.sensors].to_dict("records")],
            })
        with engine.begin() as con:
            if len(meas):
                _replace(con, measurements_t, meas, measurements_t.c.event_id == eid)
            for m in models:
                tl = service.timeline(run, m, eid)
                if tl is None:
                    continue
                s = tl["series"]
                df = pd.DataFrame({"ts": pd.to_datetime(s["ts"]), "event_id": eid, "model": m,
                                   "step_id": s["step_id"], "score": s["score"], "threshold": tl["threshold"],
                                   "anomaly": s["anomaly"], "criticality": s["criticality"], "alarm": s["alarm"],
                                   "status_normal": s["status_normal"], "source": "batch"})
                con.execute(delete(scores_t).where((scores_t.c.event_id == eid) & (scores_t.c.model == m)
                                                   & (scores_t.c.source == "batch")))
                recs = df.replace({np.nan: None}).to_dict("records")
                for i in range(0, len(recs), 5000):
                    con.execute(scores_t.insert(), recs[i:i + 5000])
                con.execute(delete(alerts_t).where((alerts_t.c.event_id == eid) & (alerts_t.c.model == m)
                                                   & (alerts_t.c.source == "batch")))
                if tl["first_alarm"]:
                    a = tl["first_alarm"]
                    con.execute(alerts_t.insert(), [{
                        "event_id": eid, "model": m, "raised_at": pd.Timestamp(a["ts"]).to_pydatetime(),
                        "step_id": a["step_id"], "criticality": a["criticality"], "lead_time_h": a["lead_time_h"],
                        "top_sensors": service.top_sensors_at(run, m, eid, a["step_id"]), "source": "batch"}])
        log.info("[%d/%d] evenement %d charge (%d mesures)", k, len(ids), eid, len(meas))


def read_measurements(event_id: int) -> pd.DataFrame | None:
    """Mesures depuis la base (None si absentes)."""
    try:
        with get_engine().connect() as con:
            rows = con.execute(select(measurements_t).where(measurements_t.c.event_id == event_id)
                               .order_by(measurements_t.c.step_id)).mappings().all()
    except Exception:
        return None
    if not rows:
        return None
    vals = pd.DataFrame([json.loads(r["values"]) if isinstance(r["values"], str) else r["values"] for r in rows])
    meta = pd.DataFrame({"id": [r["step_id"] for r in rows], "time_stamp": [r["ts"] for r in rows],
                         "status_type_id": [r["status_type_id"] for r in rows],
                         "is_train": [r["is_train"] for r in rows]})
    df = pd.concat([meta, vals.astype("float32")], axis=1)
    return df.set_index("id", drop=False)


def save_live(event_id: int, model: str, rows: list[dict], alert: dict | None) -> None:
    try:
        with get_engine().begin() as con:
            if rows:
                con.execute(scores_t.insert(), [{**r, "event_id": event_id, "model": model, "source": "live"}
                                                for r in rows])
            if alert:
                con.execute(alerts_t.insert(), [{**alert, "event_id": event_id, "model": model, "source": "live"}])
    except Exception as exc:
        log.debug("ecriture live ignoree : %s", exc)


def clear_live(event_id: int, model: str) -> None:
    try:
        with get_engine().begin() as con:
            for t in (scores_t, alerts_t):
                con.execute(delete(t).where((t.c.event_id == event_id) & (t.c.model == model) & (t.c.source == "live")))
    except Exception:
        pass


def list_alerts(limit: int = 200) -> list[dict]:
    try:
        with get_engine().connect() as con:
            rows = con.execute(select(alerts_t).order_by(alerts_t.c.id.desc()).limit(limit)).mappings().all()
        return [dict(r) for r in rows]
    except Exception:
        return []
