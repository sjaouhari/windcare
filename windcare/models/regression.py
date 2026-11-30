"""Baselines : regression des temperatures des composants a partir des conditions d'exploitation.

Idee NBM : la temperature d'un roulement depend surtout du vent, de la puissance produite, de
la vitesse de rotation et de la temperature exterieure. On predit ce qu'elle devrait valoir,
et l'ecart (residu) neutralise l'effet du vent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from windcare.models.base import NormalBehaviorModel
from windcare.preprocessing import Preprocessor


class RidgeNBM(NormalBehaviorModel):
    name = "ridge"
    needs_domain = True

    def _inputs(self, X: pd.DataFrame, pre: Preprocessor) -> pd.DataFrame:
        Z = pre.regression_inputs(X)
        sq = (X[pre.spec.context] ** 2).add_suffix("_sq")   # non-linearite simple (courbe de puissance)
        return pd.concat([Z, sq], axis=1)

    def fit(self, X, pre, fit_mask, val_mask):
        self.monitored = list(pre.spec.targets)
        Z = self._inputs(X, pre)
        self.model = Ridge(alpha=self.params.get("alpha", 1.0))
        self.model.fit(Z[fit_mask].to_numpy(), X.loc[fit_mask, self.monitored].to_numpy())

    def residuals(self, X, pre):
        Z = self._inputs(X, pre)
        pred = self.model.predict(Z.to_numpy())
        return pd.DataFrame(X[self.monitored].to_numpy() - pred, index=X.index, columns=self.monitored)


class LightGBMNBM(NormalBehaviorModel):
    name = "lgbm"
    needs_domain = True

    def fit(self, X, pre, fit_mask, val_mask):
        p = dict(self.params)
        max_rows = p.pop("max_train_rows", 30000)
        self.monitored = list(pre.spec.targets)
        Z = pre.regression_inputs(X)
        idx = np.flatnonzero(fit_mask)
        if len(idx) > max_rows:
            idx = np.sort(np.random.default_rng(self.seed).choice(idx, max_rows, replace=False))
        Zf = Z.iloc[idx].to_numpy()
        self.models = {}
        for t in self.monitored:
            m = LGBMRegressor(random_state=self.seed, verbose=-1, subsample_freq=1, **p)
            m.fit(Zf, X[t].iloc[idx].to_numpy())
            self.models[t] = m

    def residuals(self, X, pre):
        Z = pre.regression_inputs(X).to_numpy()
        out = {t: X[t].to_numpy() - m.predict(Z) for t, m in self.models.items()}
        return pd.DataFrame(out, index=X.index)
