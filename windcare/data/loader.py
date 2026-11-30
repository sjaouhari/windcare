"""Acces aux donnees ingerees (parquet) et aux metadonnees."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from windcare.config import Paths, load_config

META = ["id", "time_stamp", "asset_id", "status_type_id", "is_train"]


@lru_cache(maxsize=1)
def load_events() -> pd.DataFrame:
    p = Paths().meta
    f = p / "events_summary.csv" if (p / "events_summary.csv").exists() else p / "events.csv"
    ev = pd.read_csv(f, parse_dates=["event_start", "event_end"])
    ev["event_description"] = ev["event_description"].fillna("")
    return ev


@lru_cache(maxsize=3)
def load_catalog(farm: str) -> pd.DataFrame:
    return pd.read_csv(Paths().meta / f"sensors_{farm}.csv")


@dataclass
class EventData:
    farm: str
    event_id: int
    asset_id: int
    label: str
    start_id: int
    end_id: int
    start: pd.Timestamp
    end: pd.Timestamp
    description: str
    df: pd.DataFrame = field(repr=False)

    @property
    def sensors(self) -> list[str]:
        return [c for c in self.df.columns if c not in META]

    @property
    def train(self) -> pd.DataFrame:
        return self.df[self.df["is_train"]]

    @property
    def pred(self) -> pd.DataFrame:
        return self.df[~self.df["is_train"]]

    def normal_mask(self, normal_status: list[int] | None = None) -> pd.Series:
        ns = normal_status or load_config()["data"]["normal_status"]
        return self.df["status_type_id"].isin(ns)

    @property
    def is_anomaly(self) -> bool:
        return self.label == "anomaly"


def get_event_info(event_id: int) -> pd.Series:
    ev = load_events()
    row = ev[ev["event_id"] == event_id]
    if row.empty:
        raise KeyError(f"evenement {event_id} inconnu")
    return row.iloc[0]


def load_event(event_id: int, columns: list[str] | None = None) -> EventData:
    info = get_event_info(event_id)
    df = pd.read_parquet(Paths().event_parquet(info["farm"], event_id), columns=columns)
    df = df.set_index("id", drop=False).sort_index()
    df.index.name = "idx"
    return EventData(
        farm=info["farm"], event_id=int(event_id), asset_id=int(info["asset_id"]), label=info["event_label"],
        start_id=int(info["event_start_id"]), end_id=int(info["event_end_id"]),
        start=info["event_start"], end=info["event_end"], description=str(info["event_description"]), df=df,
    )
