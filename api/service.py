"""Logique metier de l'API : frises, capteurs responsables, rejeu en flux d'un historique de turbine."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from windcare.config import Paths, load_config
from windcare.data.loader import load_catalog, load_event, load_events
from windcare.detection import Scorer
from windcare.evaluation.care import criticality
from windcare.evaluation.evaluate import (META_COLS, available_models, ensemble_contributions, event_scores,
                                          load_z, split_events)

STEP_H = 10 / 60


# ---------------------------------------------------------------------- configuration
@lru_cache(maxsize=4)
def _best(run: str) -> dict:
    f = Paths().run_dir(run) / "best_detection.json"
    return json.loads(f.read_text()) if f.exists() else {}


def det_cfg(run: str, model: str) -> dict:
    b = _best(run)
    det = b.get("per_model", {}).get(model.replace("_blind", "")) or b.get("common") or {}
    return load_config({"detection": det})


def models(run: str) -> list[str]:
    ms = available_models(run)
    members = load_config()["models"]["ensemble"]["members"]
    if all(m in ms for m in members):
        ms = ms + ["ensemble"]
    return [m for m in ms if m != "ensemble" or "ensemble" in ms]


def default_model(run: str) -> str:
    res = results_table(run)
    if res is not None and not res.empty:
        dev = res[res["split"] == "dev"]
        if not dev.empty:
            return str(dev.sort_values("care", ascending=False).iloc[0]["model"])
    ms = models(run)
    return "ensemble" if "ensemble" in ms else ms[0]


def results_table(run: str) -> pd.DataFrame | None:
    f = Paths().run_dir(run) / "care_summary.csv"
    return pd.read_csv(f) if f.exists() else None


def events_detail(run: str) -> pd.DataFrame | None:
    f = Paths().run_dir(run) / "care_events.csv"
    return pd.read_csv(f) if f.exists() else None


def _ignore_status(ev: pd.Series, cfg: dict) -> bool:
    return bool(cfg["evaluation"]["ignore_status_farm_a_anomalies"] and ev["farm"] == "A"
                and ev["event_label"] == "anomaly")


def _event_row(eid: int) -> pd.Series:
    ev = load_events()
    return ev[ev["event_id"] == eid].iloc[0]


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


# ---------------------------------------------------------------------- liste des evenements
def list_events(run: str, model: str) -> list[dict]:
    ev = load_events().merge(split_events()[["event_id", "split"]], on="event_id")
    det = events_detail(run)
    if det is not None:
        d = det[det["model"] == model][["event_id", "detected", "lead_time_days", "max_criticality",
                                        "n_alarm_episodes"]]
        ev = ev.merge(d, on="event_id", how="left")
    cols = ["event_id", "farm", "asset_id", "event_label", "event_start", "event_end", "event_description",
            "split", "detected", "lead_time_days", "max_criticality", "n_alarm_episodes"]
    ev = ev[[c for c in cols if c in ev.columns]].sort_values(["farm", "event_label", "event_id"])
    return [{k: _jsonable(v) for k, v in r.items()} for r in ev.to_dict("records")]


# ---------------------------------------------------------------------- frise d'un evenement
def timeline(run: str, model: str, eid: int, include_val_days: float = 7.0) -> dict | None:
    cfg = det_cfg(run, model)
    try:
        s, thr = event_scores(run, model, eid, cfg)
    except FileNotFoundError:
        return None
    ev = _event_row(eid)
    ignore = _ignore_status(ev, cfg)
    pred = s[s["is_pred"]].copy()
    normal = pred["status_type_id"].isin(cfg["data"]["normal_status"]).to_numpy()
    pred["anomaly"] = pred["score"] > thr
    pred["criticality"] = criticality(pred["anomaly"].to_numpy(), np.ones(len(pred), bool) if ignore else normal)
    ct = cfg["detection"]["criticality_threshold"]
    pred["alarm"] = pred["criticality"] >= ct
    pred["status_normal"] = normal
    # fin de la periode d'entrainement (pour situer le niveau normal)
    hist = s[~s["is_pred"]].tail(int(include_val_days * 144))
    first_alarm = None
    before_end = pred.index <= ev["event_end_id"]
    hits = np.flatnonzero(pred["alarm"].to_numpy() & before_end)
    if len(hits) == 0:
        hits = np.flatnonzero(pred["alarm"].to_numpy())
    if len(hits):
        i = hits[0]
        sid = int(pred.index[i])
        first_alarm = {"ts": pred["time_stamp"].iloc[i].isoformat(), "step_id": sid,
                       "criticality": int(pred["criticality"].iloc[i]),
                       "lead_time_h": float((ev["event_end_id"] - sid) * STEP_H)}
    return {
        "event_id": eid, "model": model, "threshold": thr, "criticality_threshold": ct,
        "ignore_status": ignore,
        "event": {k: _jsonable(ev[k]) for k in ["farm", "asset_id", "event_label", "event_start", "event_end",
                                                  "event_start_id", "event_end_id", "event_description"]},
        "detection": {k: _jsonable(v) for k, v in cfg["detection"].items()},
        "first_alarm": first_alarm,
        "history": {"ts": hist["time_stamp"].astype(str).tolist(), "score": hist["score"].round(4).tolist()},
        "series": {
            "ts": pred["time_stamp"].astype(str).tolist(), "step_id": pred.index.astype(int).tolist(),
            "score": pred["score"].round(4).tolist(), "anomaly": pred["anomaly"].tolist(),
            "criticality": pred["criticality"].astype(int).tolist(), "alarm": pred["alarm"].tolist(),
            "status_normal": pred["status_normal"].tolist(),
        },
    }


# ---------------------------------------------------------------------- capteurs responsables
def _z_pred(run: str, model: str, eid: int) -> pd.DataFrame:
    if model == "ensemble":
        z = ensemble_contributions(run, load_config()["models"]["ensemble"]["members"], eid)
        meta = load_z(run, load_config()["models"]["ensemble"]["members"][0], eid)[META_COLS]
        return z[meta["is_pred"].to_numpy()]
    z = load_z(run, model, eid)
    return z[z["is_pred"]].drop(columns=META_COLS)


def _describe(farm: str, cols: list[str]) -> pd.DataFrame:
    cat = load_catalog(farm).set_index("sensor_name")
    rows = []
    for c in cols:
        base = c[:-4] if c.endswith(("_sin", "_cos")) else c
        r = cat.loc[base] if base in cat.index else None
        rows.append({"feature": c, "sensor": base,
                     "description": (r["description"] if r is not None else base) + (" (angle)" if base != c else ""),
                     "unit": r["unit"] if r is not None else "", "subsystem": r["subsystem"] if r is not None else "other",
                     "subsystem_label": r["subsystem_label"] if r is not None else "Autre"})
    return pd.DataFrame(rows)


def top_sensors(run: str, model: str, eid: int, end_step: int | None = None, window: int = 144,
                k: int = 10) -> dict:
    """Contribution de chaque capteur a l'ecart sur `window` pas avant `end_step` (defaut : premiere alerte,
    sinon fin de la fenetre d'evenement)."""
    ev = _event_row(eid)
    Z = _z_pred(run, model, eid)
    if end_step is None:
        tl = timeline(run, model, eid)
        end_step = tl["first_alarm"]["step_id"] if tl and tl["first_alarm"] else int(ev["event_end_id"])
    W = Z[(Z.index <= end_step)].tail(window)
    if W.empty:
        W = Z.head(window)
    contrib = (W.astype(np.float64) ** 2).mean()
    share = contrib / contrib.sum() if contrib.sum() > 0 else contrib
    signed = W.mean()
    order = share.sort_values(ascending=False).index[:k]
    d = _describe(ev["farm"], list(order))
    d["share"] = share[order].to_numpy().round(4)
    d["mean_z"] = signed[order].to_numpy().round(3)
    sub = _describe(ev["farm"], list(share.index)).assign(share=share.to_numpy())
    subsys = sub.groupby(["subsystem", "subsystem_label"])["share"].sum().sort_values(ascending=False)
    return {
        "event_id": eid, "model": model, "end_step": int(end_step), "window": window,
        "sensors": [{k2: _jsonable(v) for k2, v in r.items()} for r in d.to_dict("records")],
        "subsystems": [{"subsystem": a, "label": b, "share": round(float(v), 4)} for (a, b), v in subsys.items()],
    }


def top_sensors_at(run: str, model: str, eid: int, step_id: int, k: int = 5) -> list[dict]:
    return [{"sensor": s["sensor"], "description": s["description"], "share": s["share"]}
            for s in top_sensors(run, model, eid, step_id, k=k)["sensors"]]


def sensor_series(run: str, model: str, eid: int, features: list[str]) -> dict:
    """Ecart standardise et valeur mesuree des capteurs demandes sur la periode de prediction."""
    ev = load_event(eid)
    Z = _z_pred(run, model, eid)
    feats = [f for f in features if f in Z.columns][:6]
    out = {"ts": ev.df.loc[Z.index, "time_stamp"].astype(str).tolist(), "features": []}
    desc = _describe(ev.farm, feats).set_index("feature")
    for f in feats:
        base = desc.at[f, "sensor"]
        raw = ev.df.loc[Z.index, base] if base in ev.df.columns else pd.Series(np.nan, index=Z.index)
        out["features"].append({"feature": f, "description": desc.at[f, "description"], "unit": desc.at[f, "unit"],
                                "z": Z[f].round(3).tolist(),
                                "value": [None if v != v else round(float(v), 3) for v in raw.to_numpy()]})
    return out


# ---------------------------------------------------------------------- import d'un fichier
def read_scada_csv(raw: bytes) -> pd.DataFrame:
    """CSV SCADA au format CARE (';'), colonnes capteurs avec ou sans suffixe _avg."""
    import io
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    drop = [c for c in df.columns if c.endswith(("_min", "_max", "_std"))]
    df = df.drop(columns=drop).rename(columns=lambda c: c[:-4] if c.endswith("_avg") else c)
    if "time_stamp" not in df:
        raise ValueError("colonne time_stamp manquante")
    df["time_stamp"] = pd.to_datetime(df["time_stamp"])
    if "status_type_id" not in df:
        df["status_type_id"] = 0
    return df.sort_values("time_stamp").reset_index(drop=True)


def score_dataframe(run: str, model: str, eid: int, df: pd.DataFrame) -> dict:
    """Applique le(s) modele(s) appris pour la turbine de l'evenement `eid` a des mesures importees."""
    cfg = det_cfg(run, model)
    members = cfg["models"]["ensemble"]["members"] if model == "ensemble" else [model]
    parts, contribs, warmup = [], [], 0
    for m in members:
        path = Paths().run_dir(run) / m / f"{eid}_detector.joblib"
        if not path.exists():
            raise FileNotFoundError(f"modele {m} non disponible pour cette turbine")
        det = joblib.load(path)
        missing = [s for s in det.pre.sensors_in if s not in df.columns]
        if missing:
            raise ValueError(f"{len(missing)} capteur(s) attendu(s) absent(s) du fichier : {', '.join(missing[:8])}")
        mcfg = cfg if model == "ensemble" else det_cfg(run, m)
        sc = Scorer(mcfg["detection"])
        z = det.z_raw(df)
        s = sc.score(z)
        _, thr_m = event_scores(run, m, eid, mcfg)
        parts.append(s.to_numpy() / thr_m if model == "ensemble" else s.to_numpy())
        contribs.append((z.astype(np.float64) ** 2) / max(1, z.shape[1]) / len(members))
        warmup = max(warmup, sc.warmup)
    score = np.mean(parts, axis=0)
    _, thr = event_scores(run, model, eid, cfg)
    anomaly = score > thr
    anomaly[:warmup] = False                     # fenetres glissantes incompletes : pas de decision
    normal = df["status_type_id"].isin(cfg["data"]["normal_status"]).to_numpy()
    crit = criticality(anomaly, normal)
    ct = cfg["detection"]["criticality_threshold"]
    alarm = crit >= ct
    first = None
    if alarm.any():
        i = int(np.argmax(alarm))
        zc = contribs[0]
        for c in contribs[1:]:
            zc = zc.add(c, fill_value=0)
        win = zc.iloc[max(0, i - 143): i + 1].mean()
        top = (win / win.sum()).sort_values(ascending=False).head(5)
        d = _describe(_event_row(eid)["farm"], list(top.index))
        first = {"ts": df["time_stamp"].iloc[i].isoformat(), "criticality": int(crit[i]),
                 "top_sensors": [{"sensor": r.sensor, "description": r.description,
                                  "subsystem_label": r.subsystem_label, "share": round(float(top[r.feature]), 3)}
                                 for r in d.itertuples()]}
    return {"model": model, "turbine_event": eid, "threshold": thr, "criticality_threshold": ct,
            "n_rows": len(df), "warmup_rows": int(min(warmup, len(df))),
            "ts": df["time_stamp"].astype(str).tolist(), "score": np.round(score, 4).tolist(),
            "criticality": crit.astype(int).tolist(), "status_normal": normal.tolist(),
            "max_criticality": int(crit.max()) if len(crit) else 0, "first_alarm": first}


def sample_csv(eid: int, history_days: float = 5.0) -> str:
    """Exemple d'import : fin de l'apprentissage + periode surveillee, au format CARE (';', suffixe _avg)."""
    e = load_event(eid)
    pos = np.flatnonzero(~e.df["is_train"].to_numpy())[0]
    part = e.df.iloc[max(0, pos - int(history_days * 144)):]
    out = part[["time_stamp", "asset_id", "status_type_id"] + e.sensors].copy()
    out.columns = ["time_stamp", "asset_id", "status_type_id"] + [f"{s}_avg" for s in e.sensors]
    return out.to_csv(sep=";", index=False, float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------- rejeu en flux
class StreamReplayer:
    """Rejoue la periode de prediction d'un evenement pas a pas, comme un flux SCADA :
    a chaque paquet, les mesures recues sont pretraitees, passees dans le(s) modele(s) entraine(s),
    puis le score, la criticite et l'alerte sont mis a jour de facon incrementale."""

    HISTORY = 300      # residus conserves (>= lissage des residus + lissage du score), ajuste par modele
    RAW_CONTEXT = 300  # mesures brutes de contexte pour le pretraitement (moyennes 6 h, fenetre LSTM 4 h)

    def __init__(self, run: str, model: str, eid: int, measurements: pd.DataFrame | None = None):
        self.run, self.model, self.eid = run, model, eid
        self.cfg = det_cfg(run, model)
        self.ev = _event_row(eid)
        members = self.cfg["models"]["ensemble"]["members"] if model == "ensemble" else [model]
        self.members = []
        for m in members:
            d = Paths().run_dir(run) / m / f"{eid}_detector.joblib"
            if not d.exists():
                raise FileNotFoundError(f"modele {m} non sauvegarde pour l'evenement {eid}")
            mcfg = det_cfg(run, m) if model != "ensemble" else self.cfg
            sc = Scorer(mcfg["detection"])
            _, thr = event_scores(run, m, eid, mcfg)
            self.members.append((joblib.load(d), sc, thr))
        _, self.threshold = event_scores(run, model, eid, self.cfg)
        df = measurements if measurements is not None else load_event(eid).df
        self.df = df.sort_index()
        pred_pos = np.flatnonzero(~self.df["is_train"].to_numpy().astype(bool))
        self.start = int(pred_pos[0])
        self.pos = self.start
        self.HISTORY = max(300, max(sc.residual_window + sc.smooth_window for _, sc, _ in self.members) + 24)
        # amorcage : residus des derniers pas avant la periode surveillee (moyennes glissantes pleines)
        prime = self.df.iloc[max(0, self.start - self.HISTORY - 100): self.start]
        self.z_hist = [det.z_raw(prime).tail(self.HISTORY) if len(prime) else None for det, _, _ in self.members]
        self.crit = 0
        self.alarm_sent = False
        self.ct = self.cfg["detection"]["criticality_threshold"]
        self.ignore = _ignore_status(self.ev, self.cfg)
        self.normal_status = set(self.cfg["data"]["normal_status"])

    @property
    def total(self) -> int:
        return len(self.df) - self.start

    def step(self, n: int = 6) -> dict | None:
        if self.pos >= len(self.df):
            return None
        lo = max(0, self.pos - self.RAW_CONTEXT)
        hi = min(len(self.df), self.pos + n)
        buf = self.df.iloc[lo:hi]
        new = hi - self.pos
        scores = []
        for j, (det, sc, thr) in enumerate(self.members):
            z_new = det.z_raw(buf).iloc[-new:]
            # historique complet + nouveaux points : chaque nouveau point a sa fenetre glissante pleine
            zh = z_new if self.z_hist[j] is None else pd.concat([self.z_hist[j], z_new])
            s = sc.score(zh).iloc[-new:].to_numpy()
            self.z_hist[j] = zh.tail(self.HISTORY)
            scores.append(s / thr if self.model == "ensemble" else s)
        score = np.mean(scores, axis=0)
        rows, alert = [], None
        part = self.df.iloc[self.pos:hi]
        for i in range(new):
            st = int(part["status_type_id"].iloc[i])
            normal = self.ignore or st in self.normal_status
            anomaly = bool(score[i] > self.threshold)
            if normal:
                self.crit = max(0, min(1000, self.crit + (1 if anomaly else -1)))
            sid = int(part["id"].iloc[i])
            ts = pd.Timestamp(part["time_stamp"].iloc[i])
            rows.append({"ts": ts.isoformat(), "step_id": sid, "score": round(float(score[i]), 4),
                         "anomaly": anomaly, "criticality": self.crit, "alarm": self.crit >= self.ct,
                         "status_normal": bool(st in self.normal_status)})
            if self.crit >= self.ct and not self.alarm_sent:
                self.alarm_sent = True
                zlast = self.z_hist[0].tail(144)
                contrib = (zlast.astype(np.float64) ** 2).mean().sort_values(ascending=False).head(5)
                d = _describe(self.ev["farm"], list(contrib.index))
                alert = {"raised_at": ts.isoformat(), "step_id": sid, "criticality": self.crit,
                         "lead_time_h": round((int(self.ev["event_end_id"]) - sid) * STEP_H, 1),
                         "top_sensors": [{"sensor": r.sensor, "description": r.description,
                                          "share": round(float(contrib[r.feature] / contrib.sum()), 3)}
                                         for r in d.itertuples()]}
        self.pos = hi
        return {"rows": rows, "alert": alert, "progress": round((self.pos - self.start) / max(1, self.total), 4)}
