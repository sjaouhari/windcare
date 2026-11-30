"""Score CARE (Coverage, Accuracy, Reliability, Earliness).

Reimplementation fidele de la definition des auteurs du dataset :
Gueck, Roelofs, Faulstich, "CARE to Compare: A Real-World Benchmark Dataset for Early Fault
Detection in Wind Turbine Data", Data 2024, 9(12), 138 (doi:10.3390/data9120138), et de
l'implementation de reference (paquet energy-fault-detector, Fraunhofer IEE).

  * Coverage    : F-beta (beta=0.5) point par point sur les evenements d'anomalie
  * Accuracy    : exactitude point par point sur les evenements normaux
  * Reliability : F-beta (beta=0.5) au niveau evenement (detecte = criticite >= seuil avant la panne)
  * Earliness   : score pondere, poids 1 sur le premier quart de la fenetre puis decroissance lineaire a 0

CARE = 0 si aucune anomalie n'est detectee ; = Accuracy moyenne si celle-ci est <= 0.5 ;
sinon moyenne ponderee (Coverage 1, Earliness 1, Reliability 1, Accuracy 2).
Seuls les points en fonctionnement normal (statut 0 ou 2) sont evalues, sauf ignore_normal_index.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def criticality(anomalies: np.ndarray, normal: np.ndarray | None = None, max_crit: int = 1000) -> np.ndarray:
    """Algorithme 1 de l'article : +1 si anomalie en fonctionnement normal, -1 si pas d'anomalie
    en fonctionnement normal, inchange sinon ; borne dans [0, max_crit]."""
    a = np.asarray(anomalies, dtype=bool)
    n = np.ones_like(a) if normal is None else np.asarray(normal, dtype=bool)
    deltas = np.where(n & a, 1, np.where(n & ~a, -1, 0))
    out = np.empty(len(deltas), dtype=np.int64)
    c = 0
    for i, d in enumerate(deltas):
        c = max(0, min(max_crit, c + d))
        out[i] = c
    return out


def earliness_weights(n: int, start_of_descend: tuple[int, int] = (1, 4)) -> np.ndarray:
    """Poids du score pondere (identiques a l'implementation de reference)."""
    num, den = start_of_descend
    sod = num / den
    scale = int(den)
    scaled = n * scale
    cp = int(scaled * sod)
    x = np.linspace(0, scale, scaled)
    w = np.zeros(scaled)
    w[:cp] = scale
    w[cp:] = scale / (1 - sod) - (1 / (1 - sod)) * x[cp:]
    return w[::scale] / scale


def _fbeta(tp: int, fp: int, fn: int, beta: float) -> float:
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return 0.0 if denom == 0 else (1 + b2) * tp / denom


@dataclass
class EventResult:
    event_id: int
    event_label: str
    weighted_score: float
    max_criticality: int
    first_detection_id: float
    f_beta_score: float
    accuracy: float
    tp: int
    fp: int
    tn: int
    fn: int
    detected: bool = False


@dataclass
class CAREScore:
    beta_coverage: float = 0.5
    beta_reliability: float = 0.5
    w_coverage: float = 1.0
    w_accuracy: float = 2.0
    w_reliability: float = 1.0
    w_earliness: float = 1.0
    criticality_threshold: int = 72
    start_of_descend: tuple[int, int] = (1, 4)
    results: list[EventResult] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict) -> "CAREScore":
        w = cfg["evaluation"]["care_weights"]
        b = cfg["evaluation"]["beta"]
        return cls(beta_coverage=b, beta_reliability=b, w_coverage=w["coverage"], w_accuracy=w["accuracy"],
                   w_reliability=w["reliability"], w_earliness=w["earliness"],
                   criticality_threshold=cfg["detection"]["criticality_threshold"])

    def evaluate_event(self, event_id: int, event_label: str, event_start: int, event_end: int,
                       predicted: pd.Series, normal_index: pd.Series | None = None,
                       ignore_normal_index: bool = False) -> EventResult:
        """predicted / normal_index : series booleennes indexees par l'identifiant de pas de temps
        (colonne `id`), restreintes a la periode de prediction."""
        if event_label not in ("anomaly", "normal"):
            raise ValueError("event_label doit valoir 'anomaly' ou 'normal'")
        pred = predicted.sort_index().astype(bool)
        if normal_index is None or ignore_normal_index:
            normal = pd.Series(True, index=pred.index)
        else:
            normal = normal_index.reindex(pred.index).fillna(True).astype(bool)

        idx = pred.index.to_numpy()
        gt = ~normal.to_numpy()
        in_event = (idx >= event_start) & (idx <= event_end)
        if event_label == "anomaly":
            gt = gt | in_event

        ws = np.nan
        if event_label == "anomaly":
            ev_pred = pred.to_numpy()[in_event]
            if len(ev_pred) == 0:
                raise ValueError(f"evenement {event_id} : aucune donnee dans la fenetre")
            w = earliness_weights(len(ev_pred), self.start_of_descend)
            ws = float(np.sum(ev_pred * w) / np.sum(w))

        until_end = idx <= event_end
        crit = criticality(pred.to_numpy()[until_end], normal.to_numpy()[until_end])
        max_crit = int(crit.max()) if len(crit) else 0
        first = np.nan
        if event_label == "anomaly" and (crit >= self.criticality_threshold).any():
            first = float(idx[until_end][np.argmax(crit >= self.criticality_threshold)])

        m = normal.to_numpy()
        y, p = gt[m], pred.to_numpy()[m]
        tp = int(np.sum(y & p)); fp = int(np.sum(~y & p)); tn = int(np.sum(~y & ~p)); fn = int(np.sum(y & ~p))
        acc = (tp + tn) / max(1, len(y))
        fb = _fbeta(tp, fp, fn, self.beta_coverage) if event_label == "anomaly" else np.nan

        res = EventResult(event_id, event_label, ws, max_crit, first, fb, acc, tp, fp, tn, fn,
                          detected=max_crit >= self.criticality_threshold)
        self.results.append(res)
        return res

    # ------------------------------------------------------------------ agregats
    @property
    def table(self) -> pd.DataFrame:
        df = pd.DataFrame([r.__dict__ for r in self.results])
        if not df.empty:
            df["detected"] = df["max_criticality"] >= self.criticality_threshold
        return df

    def components(self, df: pd.DataFrame | None = None) -> dict[str, float]:
        df = self.table if df is None else df
        an = df["event_label"] == "anomaly"
        y, p = an.to_numpy(), df["detected"].to_numpy()
        tp = int(np.sum(y & p)); fp = int(np.sum(~y & p)); fn = int(np.sum(y & ~p))
        return {
            "coverage": float(df.loc[an, "f_beta_score"].mean()),
            "accuracy": float(df.loc[~an, "accuracy"].mean()),
            "reliability": _fbeta(tp, fp, fn, self.beta_reliability),
            "earliness": float(df.loc[an, "weighted_score"].mean()),
        }

    def score(self, df: pd.DataFrame | None = None) -> float:
        df = self.table if df is None else df
        if df["event_label"].nunique() < 2:
            raise ValueError("il faut au moins un evenement normal et un evenement d'anomalie")
        if not df["detected"].any():
            return 0.0
        c = self.components(df)
        if c["accuracy"] <= 0.5:
            return c["accuracy"]
        num = (c["coverage"] * self.w_coverage + c["earliness"] * self.w_earliness
               + c["accuracy"] * self.w_accuracy + c["reliability"] * self.w_reliability)
        return float(num / (self.w_coverage + self.w_earliness + self.w_accuracy + self.w_reliability))

    def summary(self, df: pd.DataFrame | None = None) -> dict[str, float]:
        df = self.table if df is None else df
        out = {"care": self.score(df), **self.components(df)}
        an = df["event_label"] == "anomaly"
        out["detected_anomalies"] = int(df.loc[an, "detected"].sum())
        out["n_anomalies"] = int(an.sum())
        out["false_alarm_events"] = int(df.loc[~an, "detected"].sum())
        out["n_normal"] = int((~an).sum())
        return out
