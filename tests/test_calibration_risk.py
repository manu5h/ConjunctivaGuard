import numpy as np
import pandas as pd

from conjunctivaguard import calibration as cal
from conjunctivaguard import risk as rk


def _overconfident(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    true_logit = (2 * y - 1) * 0.8 + rng.normal(0, 1.2, n)
    p = cal.sigmoid(true_logit * 5)          # 5x too confident
    return p, y


def test_temperature_fixes_overconfidence():
    p, y = _overconfident()
    T = cal.fit_temperature(p, y)
    pc = cal.apply_temperature(p, T)
    assert 3 < T < 8
    assert cal.ece(pc, y) < cal.ece(p, y)
    assert cal.brier(pc, y) <= cal.brier(p, y)


def test_temperature_keeps_yes_no_answers():
    p, y = _overconfident()
    T = cal.fit_temperature(p, y)
    thr = 0.26
    assert np.array_equal(p >= thr, cal.apply_temperature(p, T) >= cal.apply_temperature(thr, T))


def test_error_target():
    assert rk.error_target([0.9, 0.1, 0.3], [1, 1, 0], 0.26).tolist() == [0, 1, 1]


def test_risk_features_never_contain_the_label():
    df = pd.DataFrame({"glare_share": [0, .1], "brightness": [50, 40], "sharpness": [9, np.nan], "label": [1, 0]})
    X = rk.build_features(df, np.array([.7, .2]), .5, 8.0)
    assert "label" not in X.columns and list(X.columns) == rk.FEATURES
    assert np.isfinite(X.to_numpy()).all()


def test_oof_folds_are_group_separated_and_risk_in_0_1():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, len(rk.FEATURES))), columns=rk.FEATURES)
    groups = np.repeat(np.arange(30), 10)
    err = (X["margin"] + rng.normal(0, 1, n) < 0).astype(int).to_numpy()
    r = rk.oof_risk(X, err, groups, rk.FEATURES)       # asserts group separation inside
    assert np.all((r >= 0) & (r <= 1))


def test_risk_coverage_perfect_ranking_has_lower_aurc():
    err = np.array([0, 0, 0, 1, 1])
    good = rk.risk_coverage(np.array([.1, .2, .3, .8, .9]), err)[2]
    bad = rk.risk_coverage(np.array([.9, .8, .7, .1, .2]), err)[2]
    assert good < bad
