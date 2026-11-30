"""Pretraitement et selection de variables (ajuste uniquement sur les donnees normales d'entrainement).

Etapes :
  1. retrait des compteurs cumules (catalogue + test statistique de monotonie)
  2. angles -> (sin, cos) en mode domain
  3. retrait des capteurs trop incomplets ou quasi constants
  4. suppression des doublons (|r| > 0.995) puis plafond du nombre de variables par
     classification hierarchique sur la correlation (un representant par groupe) : c'est la
     "compression" du parc C (238 capteurs Avg)
  5. imputation (report limite puis mediane) et standardisation
Mode `domain` : utilise les descriptions (roles contexte / cible, angles, compteurs).
Mode `blind`  : ignore les descriptions, comme si les capteurs etaient totalement anonymes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from windcare.data.catalog import CONTEXT_ROLES


@dataclass
class FeatureSpec:
    features: list[str]                 # toutes les variables retenues (autoencodeur)
    context: list[str]                  # variables explicatives (vent, puissance, vitesse, pitch, T ext.)
    targets: list[str]                  # variables surveillees par les modeles de regression
    dropped: dict[str, str] = field(default_factory=dict)  # capteur -> raison du rejet


def _representatives(corr: pd.DataFrame, k: int, priority: dict[str, int] | None = None) -> list[str]:
    """Regroupe les variables en k groupes (1-|r|, lien moyen) et garde un representant par groupe."""
    cols = list(corr.columns)
    if len(cols) <= k:
        return cols
    dist = 1 - corr.abs().to_numpy()
    np.fill_diagonal(dist, 0)
    dist = np.clip((dist + dist.T) / 2, 0, None)
    labels = fcluster(linkage(squareform(dist, checks=False), method="average"), t=k, criterion="maxclust")
    keep = []
    for lab in np.unique(labels):
        members = [c for c, l in zip(cols, labels) if l == lab]
        sub = corr.loc[members, members].abs().mean()
        if priority:
            best = max(members, key=lambda c: (priority.get(c, 0), sub[c]))
        else:
            best = sub.idxmax()
        keep.append(best)
    return [c for c in cols if c in keep]


class Preprocessor:
    def __init__(self, cfg: dict, catalog: pd.DataFrame | None = None, mode: str | None = None):
        self.cfg = cfg["preprocessing"]
        self.mode = mode or self.cfg["mode"]
        if self.mode not in ("domain", "blind"):
            raise ValueError("mode doit etre 'domain' ou 'blind'")
        self.catalog = catalog if self.mode == "domain" else None
        self.spec: FeatureSpec | None = None
        self.angles: list[str] = []
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None
        self.median_: pd.Series | None = None

    # ------------------------------------------------------------------ helpers
    def _expand(self, df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
        """Construit la matrice brute (float) avec angles convertis en sin/cos."""
        out = {}
        for s in sensors:
            v = df[s].astype("float64")
            if s in self.angles:
                rad = np.deg2rad(v)
                out[f"{s}_sin"], out[f"{s}_cos"] = np.sin(rad), np.cos(rad)
            else:
                out[s] = v
        return pd.DataFrame(out, index=df.index)

    @staticmethod
    def _base(col: str) -> str:
        return col[:-4] if col.endswith(("_sin", "_cos")) else col

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, sensors: list[str]) -> "Preprocessor":
        c = self.cfg
        dropped: dict[str, str] = {}
        cand = list(sensors)
        roles: dict[str, str] = {}
        if self.catalog is not None:
            cat = self.catalog.set_index("sensor_name")
            for s in list(cand):
                if s in cat.index and bool(cat.at[s, "is_counter"]):
                    dropped[s] = "compteur cumule (catalogue)"
                    cand.remove(s)
            self.angles = [s for s in cand if s in cat.index and bool(cat.at[s, "is_angle"])]
            roles = {s: cat.at[s, "role"] for s in cand if s in cat.index}

        sub = train[cand]
        if len(sub) > 30000:
            sub = sub.iloc[np.linspace(0, len(sub) - 1, 30000).astype(int)]
        for s in list(cand):
            v = sub[s]
            nan = v.isna().mean()
            if nan > c["max_nan_fraction"]:
                dropped[s] = f"{nan:.0%} de valeurs manquantes"
                cand.remove(s); continue
            vc = v.dropna().round(6).value_counts(normalize=True)
            if len(vc) == 0 or vc.iloc[0] > c["max_mode_fraction"]:
                dropped[s] = "quasi constant"
                cand.remove(s); continue
            d = v.dropna().diff().dropna()
            if len(d) > 100 and (d >= 0).mean() > 0.995 and (d > 0).mean() > 0.3:
                dropped[s] = "monotone croissant (compteur)"
                cand.remove(s)

        X = self._expand(sub, cand)
        Xs = (X - X.mean()) / X.std().replace(0, 1)
        corr = Xs.fillna(0).corr().fillna(0)

        # priorites (mode domain) : contexte > temperatures > autres
        prio = {}
        for col in corr.columns:
            r = roles.get(self._base(col), "other")
            prio[col] = 2 if r in CONTEXT_ROLES else (1 if r == "temperature" else 0)

        kept: list[str] = []
        order = sorted(corr.columns, key=lambda x: -prio[x]) if roles else list(corr.columns)
        for col in order:
            if kept and corr.loc[col, kept].abs().max() > c["corr_dedup_threshold"]:
                dropped[col] = "doublon (|r| > %.3f)" % c["corr_dedup_threshold"]
                continue
            kept.append(col)
        kept = [x for x in corr.columns if x in kept]

        if len(kept) > c["max_features"]:
            before = set(kept)
            kept = _representatives(corr.loc[kept, kept], c["max_features"], prio if roles else None)
            for x in before - set(kept):
                dropped[x] = "regroupe avec un capteur tres correle (compression)"

        context = [x for x in kept if roles.get(self._base(x)) in CONTEXT_ROLES]
        temps = [x for x in kept if roles.get(self._base(x)) == "temperature"]
        if len(temps) > c["max_targets"]:
            temps = _representatives(corr.loc[temps, temps], c["max_targets"])

        self.spec = FeatureSpec(features=kept, context=context, targets=temps, dropped=dropped)
        self.sensors_in = sorted({self._base(x) for x in kept}, key=lambda s: sensors.index(s))
        Xk = self._expand(train[self.sensors_in], self.sensors_in)[kept]
        self.mean_ = Xk.mean()
        self.std_ = Xk.std().replace(0, 1).fillna(1)
        self.median_ = ((Xk - self.mean_) / self.std_).median().fillna(0)
        return self

    # ------------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Matrice standardisee et imputee, sur la serie contigue complete (train + prediction)."""
        assert self.spec is not None, "fit() d'abord"
        X = self._expand(df[self.sensors_in], self.sensors_in)[self.spec.features]
        X = (X - self.mean_) / self.std_
        X = X.ffill(limit=self.cfg["ffill_limit"]).fillna(self.median_)
        clip = self.cfg["clip_value"]
        return X.clip(-clip, clip).astype(np.float32)

    def regression_inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        """Contexte + moyennes glissantes causales (inertie thermique des composants)."""
        ctx = X[self.spec.context]
        parts = [ctx]
        for w in self.cfg["rolling_windows"]:
            parts.append(ctx.rolling(w, min_periods=1).mean().add_suffix(f"_m{w}"))
        return pd.concat(parts, axis=1).astype(np.float32)
