"""Du residu a l'alerte : score d'anomalie, lissage, seuil, criticite, capteurs responsables.

1. residus standardises z_j(t) = (observe - attendu - biais) / ecart-type, estimes sur la validation
2. lissage des residus signes sur `residual_window` pas : une derive lente et persistante
   (roulement qui chauffe de 1 degre de plus que prevu pendant des jours) s'accumule, le bruit s'annule
3. agregation sur les capteurs : rms (ecart global), max (un seul capteur suffit), topk
4. lissage du score sur `smooth_window` pas
5. seuil = quantile `threshold_quantile` du score sur la validation (normale, jamais vue a l'entrainement)
6. criticite CARE (+1 / -1 en fonctionnement normal) ; alerte quand elle atteint 72 (12 h nettes)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from windcare.evaluation.care import criticality
from windcare.models.base import NormalBehaviorModel
from windcare.preprocessing import Preprocessor

META_Z = ["id", "time_stamp", "status_type_id", "is_val", "is_pred"]


class AnomalyDetector:
    """Modele NBM + pretraitement + normalisation des residus (artefact sauvegarde, utilise par l'API)."""

    def __init__(self, model: NormalBehaviorModel, pre: Preprocessor):
        self.model, self.pre = model, pre

    @property
    def name(self) -> str:
        return self.model.name

    def fit(self, X: pd.DataFrame, fit_mask: np.ndarray, val_mask: np.ndarray) -> "AnomalyDetector":
        self.model.fit(X, self.pre, fit_mask, val_mask)
        rv = self.model.residuals(X, self.pre)[val_mask]
        self.res_mean = rv.mean()
        self.res_std = rv.std().clip(lower=1e-3).fillna(1.0)
        return self

    def z(self, X: pd.DataFrame) -> pd.DataFrame:
        return ((self.model.residuals(X, self.pre) - self.res_mean) / self.res_std).astype(np.float32)

    def z_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Depuis les mesures brutes (API en flux)."""
        return self.z(self.pre.transform(df))


class Scorer:
    """Transforme des residus standardises en score, seuil et alertes (parametres `detection`)."""

    def __init__(self, det_cfg: dict):
        self.residual_window = int(det_cfg.get("residual_window", 1))
        self.aggregation = det_cfg.get("aggregation", "rms")
        self.topk = int(det_cfg.get("topk", 3))
        self.smooth_window = int(det_cfg.get("smooth_window", 1))
        self.quantile = float(det_cfg["threshold_quantile"])
        self.crit_threshold = int(det_cfg["criticality_threshold"])

    def smoothed_residuals(self, Z: pd.DataFrame) -> pd.DataFrame:
        return Z.rolling(self.residual_window, min_periods=1).mean() if self.residual_window > 1 else Z

    def aggregate(self, Zs: pd.DataFrame) -> pd.Series:
        a = Zs.to_numpy(np.float64)
        if self.aggregation == "rms":
            s = np.sqrt(np.nanmean(a ** 2, axis=1))
        elif self.aggregation == "max":
            s = np.nanmax(np.abs(a), axis=1)
        elif self.aggregation == "topk":
            k = min(self.topk, a.shape[1])
            s = np.sqrt(np.mean(-np.sort(-(a ** 2), axis=1)[:, :k], axis=1))
        else:
            raise ValueError(self.aggregation)
        return pd.Series(s, index=Zs.index)

    def score(self, Z: pd.DataFrame) -> pd.Series:
        s = self.aggregate(self.smoothed_residuals(Z))
        return s.rolling(self.smooth_window, min_periods=1).mean() if self.smooth_window > 1 else s

    @property
    def warmup(self) -> int:
        """Nombre de pas en debut de serie ou les moyennes glissantes ne sont pas encore pleines."""
        return self.residual_window + self.smooth_window

    def fit_threshold(self, score: pd.Series, is_val: np.ndarray) -> float:
        mask = np.asarray(is_val, bool).copy()
        if mask.sum() > 4 * self.warmup:
            mask[: self.warmup] = False
        return float(np.quantile(score[mask], self.quantile))


def alarm_episodes(crit: np.ndarray, threshold: int) -> list[tuple[int, int]]:
    """Episodes (debut, fin) ou la criticite depasse le seuil (positions)."""
    on = crit >= threshold
    if not on.any():
        return []
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def add_alarm_columns(scores: pd.DataFrame, threshold: float, normal: pd.Series, crit_threshold: int,
                      ignore_status: bool = False) -> pd.DataFrame:
    s = scores.copy()
    s["anomaly"] = s["score"] > threshold
    n = np.ones(len(s), bool) if ignore_status else normal.reindex(s.index).fillna(True).to_numpy(bool)
    s["criticality"] = criticality(s["anomaly"].to_numpy(), n)
    s["alarm"] = s["criticality"] >= crit_threshold
    return s


def top_sensors(Z: pd.DataFrame, k: int = 10) -> pd.Series:
    """Part de l'ecart total expliquee par chaque capteur (moyenne des residus standardises au carre)."""
    contrib = (Z.astype(np.float64) ** 2).mean()
    total = contrib.sum()
    return (contrib / total if total > 0 else contrib).sort_values(ascending=False).head(k)
