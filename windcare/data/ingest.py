"""Ingestion : CARE_To_Compare.zip -> un fichier parquet par evenement, moyennes (Avg) uniquement.

On lit chaque CSV directement dans le zip (pas d'extraction : ~20 Go decompresses).
Seules les colonnes Avg sont conservees (les Min/Max/Std contiennent des valeurs impossibles,
cf. section "Known Data Issues" de la page Zenodo), converties en float32.
"""
from __future__ import annotations

import io
import logging
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from windcare.config import Paths, load_config
from windcare.data.catalog import build_catalog

log = logging.getLogger(__name__)

FARMS = ("A", "B", "C")
META_COLS = ["time_stamp", "asset_id", "id", "train_test", "status_type_id"]


def _read_small_csv(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=";", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("encodage inconnu")


def _zip_root(z: zipfile.ZipFile) -> str:
    for n in z.namelist():
        if n.endswith("Wind Farm A/event_info.csv"):
            return n[: -len("Wind Farm A/event_info.csv")]
    raise FileNotFoundError("structure du zip inattendue (Wind Farm A/event_info.csv introuvable)")


def read_metadata(z: zipfile.ZipFile) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    root = _zip_root(z)
    events, catalogs = [], {}
    for farm in FARMS:
        ev = _read_small_csv(z.read(f"{root}Wind Farm {farm}/event_info.csv"))
        ev = ev.rename(columns={"asset": "asset_id"})
        ev["farm"] = farm
        ev["event_start"] = pd.to_datetime(ev["event_start"])
        ev["event_end"] = pd.to_datetime(ev["event_end"])
        ev["event_description"] = ev["event_description"].fillna("")
        events.append(ev)
        fd = _read_small_csv(z.read(f"{root}Wind Farm {farm}/feature_description.csv"))
        catalogs[farm] = build_catalog(fd)
    events = pd.concat(events, ignore_index=True)
    events = events[["farm", "event_id", "asset_id", "event_label", "event_start", "event_end", "event_start_id",
                     "event_end_id", "event_description"]].sort_values(["farm", "event_id"]).reset_index(drop=True)
    return events, catalogs


def _avg_columns(header: list[str], catalog: pd.DataFrame) -> dict[str, str]:
    """Colonne CSV -> nom propre du capteur (suffixe _avg retire)."""
    cols = set(header)
    mapping: dict[str, str] = {}
    for name in catalog.loc[catalog["has_avg"], "sensor_name"]:
        if f"{name}_avg" in cols:
            mapping[f"{name}_avg"] = name
        elif name in cols:
            mapping[name] = name
    return mapping


def read_event_csv(z: zipfile.ZipFile, farm: str, event_id: int, catalog: pd.DataFrame) -> pd.DataFrame:
    root = _zip_root(z)
    name = f"{root}Wind Farm {farm}/datasets/{event_id}.csv"
    with z.open(name) as f:
        header = pd.read_csv(f, sep=";", nrows=0).columns.tolist()
    mapping = _avg_columns(header, catalog)
    usecols = [c for c in META_COLS if c in header] + list(mapping)
    with z.open(name) as f:
        raw = f.read()
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=";", usecols=usecols, engine="pyarrow")
    except Exception:  # repli moteur C
        df = pd.read_csv(io.BytesIO(raw), sep=";", usecols=usecols, low_memory=False)
    del raw
    df = df.rename(columns=mapping)
    sensors = list(mapping.values())
    df[sensors] = df[sensors].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    df["time_stamp"] = pd.to_datetime(df["time_stamp"])
    df["status_type_id"] = df["status_type_id"].fillna(-1).astype(np.int16)
    df["is_train"] = df["train_test"].astype(str).str.lower().eq("train")
    df = df.drop(columns=["train_test"]).sort_values("id").reset_index(drop=True)
    return df[["id", "time_stamp", "asset_id", "status_type_id", "is_train"] + sensors]


def summarize_event(df: pd.DataFrame, ev: pd.Series, normal_status: list[int]) -> dict:
    sensors = [c for c in df.columns if c not in ("id", "time_stamp", "asset_id", "status_type_id", "is_train")]
    tr, pr = df[df["is_train"]], df[~df["is_train"]]
    normal = df["status_type_id"].isin(normal_status)
    in_event = df["id"].between(ev["event_start_id"], ev["event_end_id"])
    return {
        "farm": ev["farm"], "event_id": int(ev["event_id"]),
        "n_rows": len(df), "n_sensors": len(sensors),
        "n_train": len(tr), "n_pred": len(pr), "n_event": int(in_event.sum()),
        "train_start": tr["time_stamp"].min(), "train_end": tr["time_stamp"].max(),
        "pred_start": pr["time_stamp"].min(), "pred_end": pr["time_stamp"].max(),
        "train_days": len(tr) / 144, "pred_days": len(pr) / 144,
        "normal_frac_train": float(normal[df["is_train"]].mean()),
        "normal_frac_pred": float(normal[~df["is_train"]].mean()),
        "nan_frac": float(df[sensors].isna().to_numpy().mean()),
        "dup_timestamps": int(df["time_stamp"].duplicated().sum()),
    }


def ingest(farms: tuple[str, ...] = FARMS, overwrite: bool = False, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    paths = Paths(cfg).ensure()
    normal_status = cfg["data"]["normal_status"]
    if not paths.zip.exists():
        raise FileNotFoundError(f"{paths.zip} introuvable : lancer d'abord scripts/download_dataset.py")
    summaries = []
    with zipfile.ZipFile(paths.zip) as z:
        events, catalogs = read_metadata(z)
        events.to_csv(paths.meta / "events.csv", index=False)
        for farm, cat in catalogs.items():
            cat.to_csv(paths.meta / f"sensors_{farm}.csv", index=False)
        names = set(z.namelist())
        root = _zip_root(z)
        for _, ev in events[events["farm"].isin(farms)].iterrows():
            farm, eid = ev["farm"], int(ev["event_id"])
            out = paths.event_parquet(farm, eid)
            out.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            if not out.exists() and f"{root}Wind Farm {farm}/datasets/{eid}.csv" not in names:
                log.warning("farm %s event %d absent du zip, ignore", farm, eid)
                continue
            if out.exists() and not overwrite:
                df = pd.read_parquet(out)
            else:
                df = read_event_csv(z, farm, eid, catalogs[farm])
                df.to_parquet(out, compression="zstd", index=False)
            summaries.append(summarize_event(df, ev, normal_status))
            log.info("farm %s event %3d : %6d lignes, %3d capteurs (%.1fs)", farm, eid, len(df),
                     summaries[-1]["n_sensors"], time.time() - t0)
    summary = pd.DataFrame(summaries)
    full = events.merge(summary, on=["farm", "event_id"], how="left")
    full.to_csv(paths.meta / "events_summary.csv", index=False)
    return full
