"""Suivi des experiences avec MLflow.

Le pipeline ecrit ses sorties sur disque (meta par evenement, grille de reglage, scores CARE,
ablations, figures). Ce module les enregistre dans MLflow : pour chaque etape, l'interface MLflow
montre les parametres, les metriques et les fichiers produits.

  training     un run par modele (hyperparametres, configuration) et un run enfant par evenement
               (parc, split, variables retenues, duree d'entrainement, courbe de perte de validation)
  tuning       recherche des parametres de detection sur la moitie "dev" : un run enfant par
               combinaison, comparables dans la vue "Compare" de MLflow
  evaluation   un run par modele : CARE et composantes sur dev / test / tous, delai d'alerte,
               fausses alertes par turbine et par an, CARE par parc ; detail par evenement en fichier
  ablation     anonymisation des capteurs, sensibilite des seuils, choix des capteurs
  report       tableau comparatif, reglages retenus, configuration et figures du rapport

Pourquoi apres coup plutot que pendant l'entrainement : l'entrainement tourne dans plusieurs
processus en parallele, et des ecritures simultanees dans une meme base SQLite se bloquent. Lire les
sorties sauvegardees donne les memes informations et permet de reconstituer le suivi d'un run deja
calcule (`python -m windcare track`). Chaque etape remplace ses runs precedents (suppression
logique) : relancer une commande ne cree pas de doublons.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import unicodedata
import warnings
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from windcare.config import CONFIG_PATH, Paths, load_config, path

log = logging.getLogger(__name__)

STAGES = ("training", "tuning", "evaluation", "ablation", "report")
STAGE_TAG = "windcare.stage"
MODEL_TAG = "windcare.model"
RUN_TAG = "windcare.run"
DATASET_NAME = "CARE to Compare v6"
DATASET_SOURCE = "https://doi.org/10.5281/zenodo.10958774"

SPLITS = ("dev", "test", "all")
CARE_METRICS = ["care", "coverage", "accuracy", "reliability", "earliness", "detected_anomalies", "n_anomalies",
                "false_alarm_events", "n_normal", "mean_lead_time_days", "median_lead_time_days",
                "false_alarms_per_turbine_year", "point_fpr_normal", "care_A", "care_B", "care_C"]
DETECTION_KEYS = ["residual_window", "aggregation", "topk", "smooth_window", "threshold_quantile",
                  "criticality_threshold"]


# ---------------------------------------------------------------------- configuration

def tracking_settings(cfg: dict | None = None) -> dict:
    t = {"enabled": True, "uri": "data/mlflow/mlflow.db", "artifacts": "data/mlflow/artifacts",
         "experiment": "windcare"}
    t.update((cfg or load_config()).get("tracking") or {})
    return t


def tracking_uri(cfg: dict | None = None) -> str:
    """URI du serveur de suivi : variable MLFLOW_TRACKING_URI, sinon `tracking.uri` du config.yaml
    (chemin d'une base SQLite locale, ou URI http://... d'un serveur MLflow)."""
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    uri = str(tracking_settings(cfg)["uri"])
    if "://" in uri:
        return uri
    p = path(uri)
    p.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + p.as_posix()


def _artifact_location(cfg: dict | None, uri: str) -> str | None:
    if uri.startswith(("http://", "https://", "databricks")):
        return None                                     # le serveur choisit l'emplacement
    p = path(tracking_settings(cfg)["artifacts"])
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve().as_uri()


def _quiet_mlflow() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    for name in ("mlflow", "alembic"):
        logging.getLogger(name).setLevel(logging.WARNING)


# ---------------------------------------------------------------------- helpers

def _finite(v: Any) -> bool:
    try:
        return v is not None and not isinstance(v, bool) and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _pstr(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
    return s[:6000]


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _chunks(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _key(name: str) -> str:
    """Nom de metrique MLflow valide (lettres, chiffres, _ - . / et espaces)."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9_.\-/]+", "_", s).strip("_")


def _combo_name(row: pd.Series) -> str:
    parts = [f"lissage {int(row['residual_window'])}", str(row["aggregation"]), f"q{row['threshold_quantile']}"]
    if "criticality_threshold" in row and pd.notna(row["criticality_threshold"]):
        parts.append(f"criticite {int(row['criticality_threshold'])}")
    return " · ".join(parts)


def _mtime_ms(f: Path) -> int:
    return int(f.stat().st_mtime * 1000)


def _label(model: str) -> str:
    from windcare.models import MODEL_LABELS
    return MODEL_LABELS.get(model, model)


def _events_table() -> pd.DataFrame:
    """Evenements avec parc, type et split dev/test (vide si les metadonnees ne sont pas disponibles)."""
    try:
        from windcare.evaluation.evaluate import split_events
        return split_events().set_index("event_id")
    except Exception as exc:                            # metadonnees absentes : suivi sans ces colonnes
        log.warning("suivi MLflow : evenements indisponibles (%s)", exc)
        return pd.DataFrame(columns=["farm", "event_label", "split"])


# ---------------------------------------------------------------------- tracker

class Tracker:
    """Enregistre les sorties d'un run du pipeline (data/processed/<run>) dans une experience MLflow."""

    def __init__(self, run: str = "main", cfg: dict | None = None, run_dir: Path | str | None = None,
                 uri: str | None = None):
        _quiet_mlflow()
        from mlflow.tracking import MlflowClient

        self.cfg = cfg or load_config()
        self.run = run
        self.dir = Path(run_dir) if run_dir else Paths(self.cfg).run_dir(run)
        self.figures = Paths(self.cfg).figures
        self.uri = uri or tracking_uri(self.cfg)
        self.client = MlflowClient(tracking_uri=self.uri)
        self.experiment = f"{tracking_settings(self.cfg)['experiment']}-{run}"
        exp = self.client.get_experiment_by_name(self.experiment)
        if exp is None:
            self.exp_id = self.client.create_experiment(
                self.experiment, artifact_location=_artifact_location(self.cfg, self.uri),
                tags={"mlflow.note.content": (
                    f"WindCARE, run `{run}` : detection precoce de defauts d'eoliennes (CARE to Compare v6). "
                    "Modeles de comportement normal entraines par evenement, evaluation par le score CARE."),
                    RUN_TAG: run})
        else:
            if exp.lifecycle_stage == "deleted":
                self.client.restore_experiment(exp.experiment_id)
            self.exp_id = exp.experiment_id
        self._events: pd.DataFrame | None = None
        self._end: dict[str, int] = {}
        self._dataset = None                            # entite MLflow du jeu de donnees, calculee une fois

    # ------------------------------------------------------------------ bas niveau
    @property
    def events(self) -> pd.DataFrame:
        if self._events is None:
            self._events = _events_table()
        return self._events

    def _event_info(self, eid: int) -> dict:
        if eid in self.events.index:
            r = self.events.loc[eid]
            return {"farm": r.get("farm"), "event_label": r.get("event_label"), "split": r.get("split")}
        return {}

    def _new_run(self, name: str, stage: str, *, params: dict | None = None, metrics: dict | None = None,
                 steps: dict[str, list] | None = None, tags: dict | None = None, parent: str | None = None,
                 note: str | None = None, start: int | None = None, end: int | None = None) -> str:
        from mlflow.entities import Metric, Param

        t = {STAGE_TAG: stage, RUN_TAG: self.run, **{k: str(v) for k, v in (tags or {}).items() if v is not None}}
        if parent:
            t["mlflow.parentRunId"] = parent
        if note:
            t["mlflow.note.content"] = note
        start = start or int(time.time() * 1000)
        end = max(end or start, start)
        rid = self.client.create_run(self.exp_id, start_time=start, tags=t, run_name=name).info.run_id
        ms = [Metric(k, float(v), end, 0) for k, v in (metrics or {}).items() if _finite(v)]
        for k, series in (steps or {}).items():
            ms += [Metric(k, float(v), start + i, i) for i, v in enumerate(series or []) if _finite(v)]
        ps = [Param(k, _pstr(v)) for k, v in (params or {}).items() if v is not None]
        for chunk in _chunks(ps, 100):
            self.client.log_batch(rid, params=chunk, synchronous=True)
        for chunk in _chunks(ms, 1000):
            self.client.log_batch(rid, metrics=chunk, synchronous=True)
        self._end[rid] = end
        return rid

    def _finish(self, rid: str) -> None:
        self.client.set_terminated(rid, "FINISHED", end_time=self._end.pop(rid, None))

    def _run(self, name: str, stage: str, **kw) -> str:
        rid = self._new_run(name, stage, **kw)
        self._finish(rid)
        return rid

    def _clear(self, stage: str, model: str | None = None) -> int:
        flt = f"tags.`{STAGE_TAG}` = '{stage}'" + (f" and tags.`{MODEL_TAG}` = '{model}'" if model else "")
        n, token = 0, None
        while True:
            page = self.client.search_runs([self.exp_id], filter_string=flt, max_results=1000, page_token=token)
            for r in page:
                self.client.delete_run(r.info.run_id)
                n += 1
            token = page.token
            if not token:
                return n

    def _log_df(self, rid: str, df: pd.DataFrame, name: str) -> None:
        self.client.log_text(rid, df.to_csv(index=False), name)

    def _log_file(self, rid: str, f: Path, artifact_path: str | None = None) -> None:
        if f.exists():
            self.client.log_artifact(rid, str(f), artifact_path)

    def _log_dataset(self, rid: str, context: str) -> None:
        """Rattache le jeu de donnees (catalogue des 95 evenements) au run : colonne "Dataset" de MLflow."""
        try:
            import mlflow
            from mlflow.entities import DatasetInput, InputTag

            if self._dataset is None:
                ev = self.events.reset_index()
                if ev.empty:
                    return
                with warnings.catch_warnings():         # avertissement de schema (colonnes entieres) sans objet ici
                    warnings.simplefilter("ignore")
                    ds = mlflow.data.from_pandas(ev, source=DATASET_SOURCE, name=DATASET_NAME, targets="event_label")
                    self._dataset = ds._to_mlflow_entity()
            self.client.log_inputs(rid, datasets=[DatasetInput(self._dataset,
                                                               tags=[InputTag("mlflow.data.context", context)])])
        except Exception as exc:
            log.debug("dataset non rattache : %s", exc)

    def _best(self) -> dict:
        f = self.dir / "best_detection.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def _detection_cfg(self, model: str) -> dict:
        b = self._best()
        det = (b.get("per_model", {}).get(model.replace("_blind", "")) or b.get("common") or {})
        merged = {**self.cfg["detection"], **det}
        return {k: merged[k] for k in DETECTION_KEYS if k in merged}

    # ------------------------------------------------------------------ etapes
    def log_training(self, models: list[str] | None = None) -> int:
        """Un run par modele (dossier data/processed/<run>/<modele>), un run enfant par evenement."""
        if models is None:
            models = sorted(d.name for d in self.dir.iterdir() if d.is_dir() and any(d.glob("*_meta.json")))
        logs = self._run_logs()
        n = 0
        for folder in models:
            d = self.dir / folder
            metas = sorted(d.glob("*_meta.json"), key=lambda f: int(f.name.split("_")[0]))
            if not metas:
                continue
            self._clear("training", folder)
            base = folder.replace("_blind", "")
            mode = "blind" if folder.endswith("_blind") else self.cfg["preprocessing"]["mode"]
            params = {"model": base, "mode": mode, "seed": self.cfg["runtime"]["seed"],
                      **_flatten(self.cfg["preprocessing"], "preprocessing."),
                      **_flatten(self.cfg["models"].get(base, {}), "model.")}
            params["preprocessing.mode"] = mode
            rows = []
            for f in metas:
                m = json.loads(f.read_text())
                eid = int(f.name.split("_")[0])
                hist = m.get("history") or []
                rows.append({"event_id": eid, "meta": m, "file": f, "hist": hist, **self._event_info(eid),
                             **logs.get(eid, {})})
            times = [r["meta"].get("train_s") or 0 for r in rows]
            agg = {"n_events": len(rows), "train_s_total": sum(times), "train_s_mean": sum(times) / len(rows),
                   "n_features_mean": sum(len(r["meta"]["features"]) for r in rows) / len(rows)}
            if any(r["hist"] for r in rows):
                h = [r for r in rows if r["hist"]]
                agg["best_val_loss_mean"] = sum(min(r["hist"]) for r in h) / len(h)
                agg["epochs_mean"] = sum(len(r["hist"]) for r in h) / len(h)
            start = min(_mtime_ms(r["file"]) - int((r["meta"].get("train_s") or 0) * 1000) for r in rows)
            end = max(_mtime_ms(r["file"]) for r in rows)
            parent = self._new_run(
                f"entrainement · {folder}", "training", params=params, metrics=agg, tags={MODEL_TAG: folder},
                start=start, end=end,
                note=(f"Modele de comportement normal : **{_label(folder)}** (mode {mode}). Un modele est appris "
                      f"par evenement, sur les seuls points normaux de sa periode d'entrainement ; "
                      f"{len(rows)} runs enfants (un par evenement)."))
            self._log_file(parent, CONFIG_PATH)
            self._log_dataset(parent, "training")
            for r in rows:
                m, hist = r["meta"], r["hist"]
                mt = _mtime_ms(r["file"])
                child_metrics = {"train_s": m.get("train_s"), "n_features": len(m["features"]),
                                 "n_context": len(m.get("context") or []), "n_targets": len(m.get("targets") or []),
                                 "n_monitored": len(m.get("monitored") or []), "n_dropped": len(m.get("dropped") or {}),
                                 **{k: r.get(k) for k in ("n_fit", "n_val", "n_pred")}}
                if hist:
                    child_metrics.update(best_val_loss=min(hist), epochs=len(hist))
                farm = r.get("farm")
                self._run(f"evenement {r['event_id']}" + (f" · parc {farm}" if farm else ""), "training",
                          parent=parent, start=mt - int((m.get("train_s") or 0) * 1000), end=mt,
                          params={"event_id": r["event_id"], "farm": farm, "event_label": r.get("event_label"),
                                  "split": r.get("split"), "mode": m.get("mode", mode)},
                          metrics=child_metrics, steps={"val_loss": hist} if hist else None,
                          tags={MODEL_TAG: folder, "windcare.event_id": r["event_id"]})
            self._finish(parent)
            n += 1 + len(rows)
        return n

    def _run_logs(self) -> dict[int, dict]:
        """Tailles fit / val / pred par evenement, reprises des journaux de `python -m windcare run`."""
        out: dict[int, dict] = {}
        for f in sorted(self.dir.glob("run_log_*.json")):
            try:
                for r in json.loads(f.read_text()):
                    if "n_fit" in r:
                        out[int(r["event_id"])] = {k: r[k] for k in ("n_fit", "n_val", "n_pred") if k in r}
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def log_tuning(self) -> int:
        """Recherche des parametres de detection sur la moitie dev (grid_dev.csv)."""
        f = self.dir / "grid_dev.csv"
        if not f.exists():
            return 0
        g = pd.read_csv(f)
        grid = [c for c in ("residual_window", "aggregation", "threshold_quantile", "criticality_threshold")
                if c in g.columns]
        best = self._best()
        self._clear("tuning")
        t = _mtime_ms(f)
        parent = self._new_run(
            "reglage detection · dev", "tuning", start=t, end=t,
            params={"split": "dev", "n_combinations": len(g) // max(g["model"].nunique(), 1),
                    **{f"grid.{c}": sorted(g[c].unique().tolist()) for c in grid},
                    **{f"selected.common.{k}": v for k, v in (best.get("common") or {}).items()}},
            note=("Choix des parametres de detection (lissage des residus, agregation, quantile du seuil) "
                  "sur la moitie **dev** des evenements, stratifiee par parc et par type. La moitie test "
                  "n'a servi a aucun choix. Le seuil de criticite (72) fait partie de la definition CARE."))
        n = 1
        for model, sub in g.groupby("model", sort=False):
            sel = (best.get("per_model") or {}).get(model) or best.get("common") or {}
            top = sub.sort_values("care", ascending=False).iloc[0]
            mp = self._new_run(f"reglage · {model}", "tuning", parent=parent, start=t, end=t,
                               params={**{f"selected.{k}": v for k, v in sel.items()}, "n_combinations": len(sub)},
                               metrics={f"best/{c}": top[c] for c in CARE_METRICS if c in top},
                               tags={MODEL_TAG: model})
            for _, row in sub.iterrows():
                chosen = all(str(row[k]) == str(v) for k, v in sel.items() if k in row)
                self._run(_combo_name(row),
                          "tuning", parent=mp, start=t, end=t,
                          params={"model": model, **{k: row[k] for k in grid}},
                          metrics={f"dev/{c}": row[c] for c in CARE_METRICS if c in row},
                          tags={MODEL_TAG: model, "windcare.selected": str(chosen).lower()})
            self._finish(mp)
            n += 1 + len(sub)
        self._log_file(parent, f)
        self._log_file(parent, self.dir / "best_detection.json")
        self._finish(parent)
        return n

    def log_evaluation(self) -> int:
        """Un run par modele : score CARE et composantes sur dev, test et l'ensemble des evenements."""
        f = self.dir / "care_summary.csv"
        if not f.exists():
            return 0
        s = pd.read_csv(f)
        det_f = self.dir / "care_events.csv"
        detail = pd.read_csv(det_f) if det_f.exists() else None
        self._clear("evaluation")
        t = _mtime_ms(f)
        order = s[s["split"] == "test"].sort_values("care", ascending=False)["model"].tolist()
        for model in order + [m for m in s["model"].unique() if m not in order]:
            sub = s[s["model"] == model].set_index("split")
            metrics = {f"{sp}/{c}": sub.loc[sp, c] for sp in SPLITS if sp in sub.index
                       for c in CARE_METRICS if c in sub.columns}
            n_ev = {sp: int(sub.loc[sp, "n_events"]) for sp in SPLITS if sp in sub.index}
            test = sub.loc["test"] if "test" in sub.index else None
            note = (f"Evaluation par evenement, score CARE (Guck et al., 2024) : **{_label(model)}**. "
                    f"Reglages de detection choisis sur dev ({n_ev.get('dev', '?')} evenements), "
                    f"rapportes sur test ({n_ev.get('test', '?')} evenements jamais utilises pour un choix).")
            if test is not None:
                note += (f"\n\nTest : CARE **{test['care']:.3f}**, {int(test['detected_anomalies'])}/"
                         f"{int(test['n_anomalies'])} pannes detectees, {int(test['false_alarm_events'])}/"
                         f"{int(test['n_normal'])} periodes normales en alerte.")
            rid = self._new_run(
                f"evaluation · {model}", "evaluation", start=t, end=t, tags={MODEL_TAG: model},
                params={**{f"detection.{k}": v for k, v in self._detection_cfg(model).items()},
                        **_flatten(self.cfg["evaluation"], "evaluation."),
                        **{f"n_events.{k}": v for k, v in n_ev.items()},
                        "members": (self.cfg["models"]["ensemble"]["members"] if model == "ensemble" else None)},
                metrics=metrics, note=note)
            if detail is not None:
                self._log_df(rid, detail[detail["model"] == model], f"care_events_{model}.csv")
            self._log_dataset(rid, "evaluation")
            self._finish(rid)
        return s["model"].nunique()

    def log_ablation(self) -> int:
        """Anonymisation des capteurs, sensibilite des seuils, choix des capteurs."""
        self._clear("ablation")
        n = 0
        f = self.dir / "ablation_anonymization.csv"
        if f.exists():
            a = pd.read_csv(f)
            t = _mtime_ms(f)
            parent = self._new_run(
                "ablation · anonymisation", "ablation", start=t, end=t,
                params={"model": "autoencoder", **{f"detection.{k}": v for k, v in
                                                   self._detection_cfg("autoencoder").items()}},
                metrics={f"delta_blind_minus_domain/{sp}/care":
                         a[(a.model == "autoencoder_blind") & (a.split == sp)]["care"].iloc[0]
                         - a[(a.model == "autoencoder") & (a.split == sp)]["care"].iloc[0]
                         for sp in SPLITS if ((a.split == sp) & a.model.isin(["autoencoder", "autoencoder_blind"])
                                              ).sum() == 2},
                note=("Meme autoencodeur et memes reglages, avec (`domain`) ou sans (`blind`) les descriptions "
                      "des capteurs."))
            for model, sub in a.groupby("model"):
                sub = sub.set_index("split")
                self._run(f"anonymisation · {'blind' if model.endswith('_blind') else 'domain'}", "ablation",
                          parent=parent, start=t, end=t, tags={MODEL_TAG: model},
                          params={"mode": "blind" if model.endswith("_blind") else "domain"},
                          metrics={f"{sp}/{c}": sub.loc[sp, c] for sp in SPLITS if sp in sub.index
                                   for c in CARE_METRICS if c in sub.columns})
            self._log_file(parent, f)
            self._finish(parent)
            n += 1 + a["model"].nunique()
        f = self.dir / "ablation_sensitivity.csv"
        if f.exists():
            g = pd.read_csv(f)
            t = _mtime_ms(f)
            parent = self._new_run(
                "ablation · sensibilite des seuils", "ablation", start=t, end=t,
                params={"model": ",".join(g["model"].unique()), "split": "all",
                        "grid.threshold_quantile": sorted(g["threshold_quantile"].unique().tolist()),
                        "grid.criticality_threshold": sorted(g["criticality_threshold"].unique().tolist())},
                note=("Descriptif, sur les 95 evenements : aucun choix n'est fait ici. Les variantes du seuil de "
                      "criticite (36, 144) ne sont pas comparables a des CARE publies."))
            for _, row in g.iterrows():
                self._run(f"q{row['threshold_quantile']} · criticite {int(row['criticality_threshold'])}", "ablation",
                          parent=parent, start=t, end=t, tags={MODEL_TAG: row["model"]},
                          params={k: row[k] for k in ("model", *DETECTION_KEYS) if k in row},
                          metrics={f"all/{c}": row[c] for c in CARE_METRICS if c in row})
            self._log_file(parent, f)
            self._finish(parent)
            n += 1 + len(g)
        f = self.dir / "feature_selection.csv"
        if f.exists():
            fs = pd.read_csv(f)
            t = _mtime_ms(f)
            metrics = {}
            for farm, sub in fs.groupby("farm"):
                for c in fs.columns.drop(["farm", "event_id"]):
                    if pd.api.types.is_numeric_dtype(fs[c]):
                        metrics[f"farm_{farm}/{_key(c)}"] = sub[c].fillna(0).mean()
            rid = self._new_run("ablation · choix des capteurs", "ablation", start=t, end=t,
                                params={k: self.cfg["preprocessing"][k] for k in
                                        ("max_nan_fraction", "max_mode_fraction", "corr_dedup_threshold",
                                         "max_features", "max_targets")},
                                metrics=metrics,
                                note="Variables retenues par parc (moyenne par evenement) et raisons des rejets.")
            self._log_file(rid, f)
            self._finish(rid)
            n += 1
        return n

    def log_report(self) -> int:
        """Synthese : tableau comparatif sur test, reglages retenus, configuration et figures du rapport."""
        self._clear("report")
        f = self.dir / "care_summary.csv"
        s = pd.read_csv(f) if f.exists() else None
        metrics, note = {}, "Synthese du run : configuration, reglages retenus, resultats et figures du rapport."
        if s is not None:
            test = s[s["split"] == "test"].sort_values("care", ascending=False)
            metrics = {f"test_care/{r.model}": r.care for r in test.itertuples()}
            lines = ["| Modele | CARE test | Pannes detectees | Normaux en alerte |", "|---|---|---|---|"]
            lines += [f"| {_label(r.model)} | {r.care:.3f} | {int(r.detected_anomalies)}/{int(r.n_anomalies)} | "
                      f"{int(r.false_alarm_events)}/{int(r.n_normal)} |" for r in test.itertuples()]
            note += "\n\n" + "\n".join(lines)
        figs = sorted(self.figures.glob("*.png"))
        rid = self._new_run(f"synthese · {self.run}", "report", metrics=metrics, note=note,
                            params={"n_figures": len(figs)})
        for p in (f, self.dir / "best_detection.json", self.dir / "care_events.csv", CONFIG_PATH):
            self._log_file(rid, p)
        for p in figs:
            self._log_file(rid, p, "figures")
        self._finish(rid)
        return 1

    def log(self, stage: str, **kw) -> int:
        return getattr(self, f"log_{stage}")(**kw)

    def log_all(self, stages: Iterable[str] = STAGES) -> dict[str, int]:
        return {st: self.log(st) for st in stages}


# ---------------------------------------------------------------------- appels depuis la CLI

def auto(run: str, stage: str, **kw) -> bool:
    """Suivi automatique apres une commande du pipeline. Un echec du suivi n'interrompt jamais le pipeline."""
    cfg = load_config()
    if not tracking_settings(cfg).get("enabled", True):
        return False
    try:
        n = Tracker(run, cfg).log(stage, **kw)
        log.info("suivi MLflow : etape %s enregistree (%d runs)", stage, n)
        return True
    except ImportError:
        log.info("suivi MLflow ignore : mlflow n'est pas installe (pip install mlflow)")
    except Exception as exc:
        log.warning("suivi MLflow ignore (%s : %s)", type(exc).__name__, exc)
    return False
