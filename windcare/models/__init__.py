from windcare.models.base import NormalBehaviorModel
from windcare.models.deep import AutoencoderNBM, LSTMNBM
from windcare.models.regression import LightGBMNBM, RidgeNBM

MODELS: dict[str, type[NormalBehaviorModel]] = {
    "ridge": RidgeNBM,
    "lgbm": LightGBMNBM,
    "autoencoder": AutoencoderNBM,
    "lstm": LSTMNBM,
}

MODEL_LABELS = {
    "ridge": "Regression Ridge (baseline)",
    "lgbm": "LightGBM (baseline non lineaire)",
    "autoencoder": "Autoencodeur",
    "lstm": "LSTM (contexte 4 h)",
    "ensemble": "Combinaison des 4 scores",
    "autoencoder_blind": "Autoencodeur, capteurs anonymes",
}


def build_model(name: str, cfg: dict) -> NormalBehaviorModel:
    return MODELS[name](cfg["models"][name], seed=cfg["runtime"]["seed"])
