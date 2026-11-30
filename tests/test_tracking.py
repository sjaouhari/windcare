"""Suivi MLflow : structure des runs, valeurs fideles aux fichiers du pipeline, pas de doublons."""
import json

import pandas as pd
import pytest

pytest.importorskip("mlflow")

from windcare import tracking  # noqa: E402
from windcare.config import load_config  # noqa: E402


def _fake_run(d):
    """Sorties minimales d'un run : 2 modeles evalues, 2 combinaisons de reglage, 2 modeles entraines."""
    d.mkdir()
    rows = []
    for model, base in (("lgbm", 0.60), ("ensemble", 0.65)):
        for i, split in enumerate(("dev", "test", "all")):
            rows.append({"model": model, "split": split, "n_events": 4, "care": base - 0.01 * i, "coverage": 0.3,
                         "accuracy": 0.9, "reliability": 0.5, "earliness": 0.2, "detected_anomalies": 1,
                         "n_anomalies": 2, "false_alarm_events": 1, "n_normal": 2, "mean_lead_time_days": 10.0,
                         "false_alarms_per_turbine_year": 3.0})
    pd.DataFrame(rows).to_csv(d / "care_summary.csv", index=False)
    pd.DataFrame({"model": ["lgbm", "ensemble"], "event_id": [1, 1], "detected": [True, False]}).to_csv(
        d / "care_events.csv", index=False)
    (d / "best_detection.json").write_text(json.dumps(
        {"common": {"residual_window": 288, "aggregation": "max", "threshold_quantile": 0.98}, "per_model": {}}))
    pd.DataFrame([{"model": m, "residual_window": w, "aggregation": "max", "threshold_quantile": 0.98,
                   "care": 0.5 + w / 1000} for m in ("lgbm", "ensemble") for w in (36, 288)]).to_csv(
        d / "grid_dev.csv", index=False)
    for model, hist in (("lgbm", None), ("autoencoder", [0.5, 0.3, 0.2])):
        (d / model).mkdir()
        for eid in (1, 2):
            meta = {"features": ["a", "b", "c"], "context": ["a"], "targets": ["b", "c"], "monitored": ["b", "c"],
                    "dropped": {"x": "quasi constant"}, "mode": "domain", "train_s": 1.5, "history": hist}
            (d / model / f"{eid}_meta.json").write_text(json.dumps(meta))
    return d


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    events = pd.DataFrame({"event_id": [1, 2], "farm": ["A", "B"], "event_label": ["anomaly", "normal"],
                           "split": ["dev", "test"]}).set_index("event_id")
    monkeypatch.setattr(tracking, "_events_table", lambda: events)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = load_config({"tracking": {"artifacts": str(tmp_path / "artifacts")}})
    tr = tracking.Tracker("test", cfg, run_dir=_fake_run(tmp_path / "run"),
                          uri="sqlite:///" + (tmp_path / "mlflow.db").as_posix())
    tr.figures = tmp_path / "figures"
    return tr


def _runs(tr, flt=""):
    return list(tr.client.search_runs([tr.exp_id], filter_string=flt, max_results=1000))


def test_log_all_structure_and_values(tracker):
    counts = tracker.log_all()
    assert counts["training"] == 2 * (1 + 2)           # 2 modeles x (parent + 2 evenements)
    assert counts["tuning"] == 1 + 2 * (1 + 2)         # parent + 2 modeles x (parent + 2 combinaisons)
    assert counts["evaluation"] == 2 and counts["report"] == 1

    ev = {r.data.tags["windcare.model"]: r for r in _runs(tracker, "tags.`windcare.stage` = 'evaluation'")}
    assert ev["ensemble"].data.metrics["test/care"] == pytest.approx(0.64)
    assert ev["lgbm"].data.metrics["all/care"] == pytest.approx(0.58)
    assert ev["lgbm"].data.params["detection.residual_window"] == "288"
    assert ev["lgbm"].data.params["detection.criticality_threshold"] == "72"
    assert [a.path for a in tracker.client.list_artifacts(ev["lgbm"].info.run_id)] == ["care_events_lgbm.csv"]

    ae = [r for r in _runs(tracker, "tags.`windcare.model` = 'autoencoder'") if "windcare.event_id" in r.data.tags]
    assert len(ae) == 2 and {r.data.params["farm"] for r in ae} == {"A", "B"}
    assert ae[0].data.tags["mlflow.parentRunId"]
    history = tracker.client.get_metric_history(ae[0].info.run_id, "val_loss")
    assert [m.value for m in sorted(history, key=lambda m: m.step)] == [0.5, 0.3, 0.2]

    selected = _runs(tracker, "tags.`windcare.selected` = 'true'")
    assert len(selected) == 2 and {r.data.params["residual_window"] for r in selected} == {"288"}


def test_rerun_replaces_previous_runs(tracker):
    tracker.log_all()
    n = len(_runs(tracker))
    tracker.log_all()
    tracker.log_training(models=["lgbm"])
    assert len(_runs(tracker)) == n


def test_auto_never_breaks_pipeline(monkeypatch):
    def unreachable(*args, **kwargs):
        raise RuntimeError("serveur MLflow injoignable")

    monkeypatch.setattr(tracking, "Tracker", unreachable)
    assert tracking.auto("main", "evaluation") is False
