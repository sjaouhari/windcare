"""Interface commune des modeles de comportement normal (NBM)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from windcare.preprocessing import Preprocessor


class NormalBehaviorModel(ABC):
    """Un NBM apprend le comportement normal et renvoie, pour chaque pas de temps, l'ecart
    (observe - attendu) sur les variables qu'il surveille."""

    name: str = "base"
    needs_domain: bool = False      # besoin des roles contexte/cible (descriptions des capteurs)

    def __init__(self, params: dict, seed: int = 42):
        self.params = params
        self.seed = seed
        self.monitored: list[str] = []

    @abstractmethod
    def fit(self, X: pd.DataFrame, pre: Preprocessor, fit_mask: np.ndarray, val_mask: np.ndarray) -> None:
        """X : matrice standardisee de toute la serie ; masques booleens des lignes d'apprentissage / validation."""

    @abstractmethod
    def residuals(self, X: pd.DataFrame, pre: Preprocessor) -> pd.DataFrame:
        """Residus bruts sur toute la serie (memes index que X, colonnes = self.monitored)."""
