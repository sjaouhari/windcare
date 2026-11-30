"""Chargement de la configuration et chemins du projet."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"


@lru_cache(maxsize=1)
def _load_raw() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Retourne une copie de la configuration, eventuellement modifiee (dictionnaires imbriques fusionnes)."""
    cfg = copy.deepcopy(_load_raw())
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def _deep_update(base: dict, upd: dict) -> None:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def path(rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


class Paths:
    """Chemins standards derives de la configuration."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = cfg or load_config()
        d = cfg["data"]
        self.zip = path(d["zip_path"])
        self.interim = path(d["interim_dir"])
        self.processed = path(d["processed_dir"])
        self.meta = self.interim / "meta"
        self.reports = ROOT / "reports"
        self.figures = self.reports / "figures"

    def event_parquet(self, farm: str, event_id: int) -> Path:
        return self.interim / f"farm_{farm}" / f"{event_id}.parquet"

    def run_dir(self, run: str) -> Path:
        return self.processed / run

    def ensure(self) -> "Paths":
        for p in (self.interim, self.processed, self.meta, self.reports, self.figures):
            p.mkdir(parents=True, exist_ok=True)
        return self
