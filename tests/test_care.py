import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import fbeta_score

from windcare.evaluation.care import CAREScore, _fbeta, criticality, earliness_weights


def test_criticality_counts_up_and_down():
    assert criticality(np.array([1, 1, 0, 1], bool)).tolist() == [1, 2, 1, 2]
    assert criticality(np.array([0, 0, 1], bool)).tolist() == [0, 0, 1]  # jamais negative


def test_criticality_frozen_outside_normal_operation():
    a = np.array([1, 1, 1, 0], bool)
    n = np.array([1, 0, 1, 1], bool)
    assert criticality(a, n).tolist() == [1, 1, 2, 1]


def test_earliness_weights_shape():
    w = earliness_weights(400)
    assert len(w) == 400
    assert np.allclose(w[:100], 1.0)          # premier quart : poids 1
    assert np.all(np.diff(w) <= 1e-12)        # puis decroissance
    assert 0 <= w[-1] < 0.01 and w.min() >= 0


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_fbeta_matches_sklearn(beta):
    rng = np.random.default_rng(1)
    y, p = rng.random(500) < 0.3, rng.random(500) < 0.4
    tp, fp, fn = np.sum(y & p), np.sum(~y & p), np.sum(y & ~p)
    assert _fbeta(tp, fp, fn, beta) == pytest.approx(fbeta_score(y, p, beta=beta))


def _events(pred_fn):
    """2 evenements d'anomalie, 2 normaux ; 1000 pas, fenetre d'evenement 600..899."""
    care = CAREScore()
    idx = pd.RangeIndex(0, 1000)
    for eid, label in enumerate(["anomaly", "anomaly", "normal", "normal"]):
        pred = pd.Series(pred_fn(label, idx), index=idx)
        care.evaluate_event(eid, label, 600, 899, pred, pd.Series(True, index=idx))
    return care


def test_perfect_detector_scores_one():
    care = _events(lambda lab, idx: (lab == "anomaly") & (idx >= 600) & (idx <= 899))
    c = care.components()
    assert c["coverage"] == pytest.approx(1) and c["accuracy"] == pytest.approx(1)
    assert c["reliability"] == pytest.approx(1) and c["earliness"] == pytest.approx(1)
    assert care.score() == pytest.approx(1)


def test_no_detection_scores_zero():
    assert _events(lambda lab, idx: np.zeros(len(idx), bool)).score() == 0.0


def test_always_alarm_returns_accuracy():
    care = _events(lambda lab, idx: np.ones(len(idx), bool))
    assert care.components()["accuracy"] == 0.0
    assert care.score() == 0.0


def test_late_detection_has_low_earliness():
    late = _events(lambda lab, idx: (lab == "anomaly") & (idx >= 850) & (idx <= 899))
    early = _events(lambda lab, idx: (lab == "anomaly") & (idx >= 600) & (idx <= 650))
    assert late.components()["earliness"] < early.components()["earliness"]


def test_points_outside_normal_operation_are_ignored():
    care = CAREScore()
    idx = pd.RangeIndex(0, 100)
    pred = pd.Series(idx < 50, index=idx)                 # alarmes sur la 1re moitie...
    normal = pd.Series(idx >= 50, index=idx)              # ...qui est hors fonctionnement normal
    r = care.evaluate_event(0, "normal", 0, 99, pred, normal)
    assert r.accuracy == 1.0 and r.max_criticality == 0
    r2 = care.evaluate_event(1, "normal", 0, 99, pred, normal, ignore_normal_index=True)
    assert r2.accuracy == 0.5 and r2.max_criticality == 50
