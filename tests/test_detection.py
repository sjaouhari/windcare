import numpy as np
import pandas as pd
import pytest

from windcare.config import load_config
from windcare.detection import Scorer, alarm_episodes, top_sensors
from windcare.preprocessing import Preprocessor

DET = {"threshold_quantile": 0.99, "criticality_threshold": 72, "smooth_window": 1}


def _z(n=2000, k=20, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, k)), columns=[f"s{i}" for i in range(k)])


def test_max_aggregation_catches_single_sensor_fault():
    Z = _z()
    Z.loc[1500:, "s3"] += 4.0                      # un seul capteur derive
    val = np.zeros(len(Z), bool); val[:1000] = True
    for agg, expect_hit in (("max", True), ("rms", False)):
        sc = Scorer({**DET, "aggregation": agg, "residual_window": 1})
        s = sc.score(Z)
        thr = sc.fit_threshold(s, val)
        hit_rate = (s[1500:] > thr).mean()
        assert (hit_rate > 0.5) == expect_hit, (agg, hit_rate)


def test_residual_smoothing_reveals_slow_drift():
    Z = _z()
    Z.loc[1500:, "s0"] += 0.8                      # derive faible mais persistante
    val = np.zeros(len(Z), bool); val[:1000] = True
    rates = {}
    for w in (1, 144):
        sc = Scorer({**DET, "aggregation": "max", "residual_window": w})
        s = sc.score(Z)
        rates[w] = (s[1700:] > sc.fit_threshold(s, val)).mean()
    assert rates[144] > 0.8 > rates[1]


def test_alarm_episodes():
    crit = np.array([0, 50, 72, 80, 60, 10, 72, 73, 0])
    assert alarm_episodes(crit, 72) == [(2, 3), (6, 7)]
    assert alarm_episodes(np.zeros(5), 72) == []


def test_top_sensors_ranks_largest_deviation():
    Z = _z(500, 5)
    Z["s2"] *= 5
    top = top_sensors(Z, k=3)
    assert top.index[0] == "s2" and top.sum() <= 1.0 + 1e-9


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(1)
    n = 3000
    wind = rng.uniform(3, 15, n)
    df = pd.DataFrame({
        "s_wind": wind,
        "s_power": np.clip(wind ** 3, 0, 2000) + rng.normal(0, 20, n),
        "s_temp": 40 + 0.01 * wind ** 3 + rng.normal(0, 1, n),
        "s_temp_dup": None,
        "s_const": 1.0,
        "s_counter": np.cumsum(rng.uniform(0, 5, n)),
        "s_dir": rng.uniform(0, 360, n),
        "s_nan": np.where(rng.random(n) < 0.5, np.nan, 1.0) * rng.normal(size=n),
    })
    df["s_temp_dup"] = df["s_temp"] * 2 + 1          # doublon parfait
    cat = pd.DataFrame({
        "sensor_name": df.columns,
        "description": ["Wind speed", "Active power", "Gearbox bearing temperature", "Gearbox bearing temperature B",
                        "Constant", "Total active power", "Nacelle direction", "Sparse"],
        "unit": ["m/s", "kW", "degC", "degC", "", "kWh", "deg", ""],
        "is_angle": [False, False, False, False, False, False, True, False],
        "is_counter": [False, False, False, False, False, True, False, False],
        "role": ["wind", "power", "temperature", "temperature", "other", "other", "other", "other"],
    })
    return df, cat


def test_preprocessor_domain(synthetic):
    df, cat = synthetic
    pre = Preprocessor(load_config(), cat, mode="domain").fit(df, list(df.columns))
    sp = pre.spec
    assert "s_counter" in sp.dropped and "s_const" in sp.dropped and "s_nan" in sp.dropped
    assert ("s_temp" in sp.dropped) != ("s_temp_dup" in sp.dropped)   # un seul des deux doublons garde
    assert {"s_dir_sin", "s_dir_cos"} <= set(sp.features)
    assert set(sp.context) == {"s_wind", "s_power"}
    assert len(sp.targets) == 1
    X = pre.transform(df)
    assert X.shape == (len(df), len(sp.features)) and not X.isna().any().any()
    assert abs(float(X.mean().abs().max())) < 0.1


def test_preprocessor_blind_ignores_descriptions(synthetic):
    df, cat = synthetic
    pre = Preprocessor(load_config(), cat, mode="blind").fit(df, list(df.columns))
    assert "s_dir" in pre.spec.features                   # angle non reconnu
    assert pre.spec.context == [] and pre.spec.targets == []
    assert "s_counter" in pre.spec.dropped                # compteur detecte statistiquement


def test_preprocessor_caps_features():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(2000, 5))
    cols = {f"f{i}": base[:, i % 5] + 0.3 * rng.normal(size=2000) for i in range(40)}
    df = pd.DataFrame(cols)
    cfg = load_config({"preprocessing": {"max_features": 8}})
    pre = Preprocessor(cfg, None, mode="blind").fit(df, list(df.columns))
    assert len(pre.spec.features) == 8
