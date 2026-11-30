"""Catalogue des capteurs : role (contexte / cible) et sous-systeme, deduits des descriptions.

Les noms de capteurs sont anonymises (sensor_12...), mais le fichier feature_description.csv
de chaque parc donne une description courte et une unite. On s'en sert pour :
  * separer les variables de contexte (vent, puissance, vitesse, pitch, temperature exterieure)
    des variables a surveiller (temperatures des composants) ;
  * rattacher chaque capteur a un sous-systeme pour orienter le diagnostic.
Le mode "blind" du pretraitement ignore volontairement ce catalogue (etude de l'anonymisation).
"""
from __future__ import annotations

import re

import pandas as pd

SUBSYSTEM_LABELS = {
    "gearbox": "Multiplicateur (boîte de vitesses)",
    "generator": "Génératrice",
    "rotor": "Rotor / roulement principal / moyeu",
    "pitch": "Système de pitch (pales)",
    "hydraulic": "Groupe hydraulique / freins",
    "transformer": "Transformateur",
    "converter": "Convertisseur / armoires électriques",
    "grid": "Raccordement réseau (tension, courant)",
    "cooling": "Refroidissement",
    "nacelle": "Nacelle / orientation (yaw)",
    "tower": "Tour / vibrations",
    "environment": "Environnement (vent, température extérieure)",
    "other": "Autre",
}

# l'ordre compte : la premiere regle qui correspond gagne
_SUBSYSTEM_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("environment", ("wind speed", "windspeed", "estimated windspeed", "ambient temperature", "outside temperature",
                     "wind absolute direction", "wind relative direction", "absolute wind direction",
                     "relative wind direction", "external air pressure")),
    ("gearbox", ("gearbox", "gear oil", "planetary", "high speed shaft", "bypass valve gear")),
    ("transformer", ("transformer", "transformator", "hv transformer")),
    ("hydraulic", ("hydraulic", "rotor brake", "brake")),
    ("pitch", ("pitch", "axis", "blade", "battery")),
    ("generator", ("generator", "stator", "slip ring", "split ring")),
    ("rotor", ("rotor bearing", "main bearing", "axial bearing", "hub", "spinner", "nose cone", "rotor rpm",
               "rotor speed")),
    ("cooling", ("cooling", "cooler", "water", "aeration", "aerator", "fan")),
    ("converter", ("converter", "inverter", "igbt", "vcs", "vcp", "choke", "busbar", "dc link", "direct current link",
                   "cabinet", "control", "board", "power pack", "24v", "24 vdc", "torque", "internal consumption")),
    ("nacelle", ("yaw", "nacelle", "platform", "cable load")),
    ("tower", ("vibration", "tower")),
    ("grid", ("grid", "voltage", "current", "phase", "frequency", "reactive", "mains", "abb-ls", "power", "rms")),
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def subsystem_of(description: str) -> str:
    d = _norm(description)
    for name, keys in _SUBSYSTEM_RULES:
        if any(k in d for k in keys):
            return name
    return "other"


def role_of(description: str, unit: str) -> str:
    """Role d'un capteur : wind, ambient, power, speed, pitch (contexte) / temperature (cible) / other."""
    d, u = _norm(description), _norm(unit)
    if ("wind speed" in d or "windspeed" in d) and "aerat" not in d:
        return "wind"
    if d.startswith(("ambient temperature", "outside temperature", "nacelle outside temperature")):
        return "ambient"
    if u == "kw" and not any(k in d for k in ("internal", "aeration", "consumption")):
        return "power"
    if d in ("grid power", "power"):
        return "power"
    if (u in ("rpm", "1/min", "rad/s") or "rotational speed" in d or "rotor speed" in d) and not any(
        k in d for k in ("motor axis", "aerator", "yaw", "acceleration")
    ):
        return "speed"
    if "pitch angle" in d:
        return "pitch"
    if ("temp" in d) and ("c" in u or "celsius" in u):
        return "temperature"
    return "other"


CONTEXT_ROLES = ("wind", "ambient", "power", "speed", "pitch")


def build_catalog(feature_description: pd.DataFrame) -> pd.DataFrame:
    """Normalise feature_description.csv et ajoute role + sous-systeme."""
    fd = feature_description.copy()
    fd.columns = [c.strip() for c in fd.columns]
    if "statistics_type" not in fd.columns and "statistic_type" in fd.columns:
        fd = fd.rename(columns={"statistic_type": "statistics_type"})
    fd["unit"] = fd["unit"].fillna("").astype(str).str.replace("�", "deg", regex=False)
    fd["description"] = fd["description"].astype(str).str.strip()
    for col in ("is_angle", "is_counter"):
        fd[col] = fd[col].astype(str).str.lower().eq("true")
    fd["has_avg"] = fd["statistics_type"].astype(str).str.contains("average|avg")
    fd["role"] = [role_of(d, u) for d, u in zip(fd["description"], fd["unit"])]
    fd["subsystem"] = fd["description"].map(subsystem_of)
    fd["subsystem_label"] = fd["subsystem"].map(SUBSYSTEM_LABELS)
    fd["is_context"] = fd["role"].isin(CONTEXT_ROLES)
    return fd[["sensor_name", "description", "unit", "statistics_type", "has_avg", "is_angle", "is_counter",
               "role", "is_context", "subsystem", "subsystem_label"]]
