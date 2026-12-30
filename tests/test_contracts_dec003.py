"""DEC-003 regression tests: every defect from the 21 Dec review must fail closed.

Each test name says what used to happen before v0.3.
"""
import numpy as np
import pytest

from conjunctivaguard import calibration as cal
from conjunctivaguard.router import decide

GOOD = {"glare_share": 0.0, "brightness": 60.0, "sharpness": 10.0,
        "tissue_px": 5000, "valid": True, "invalid_reason": None}


def test_good_profile_still_accepted(thresholds):
    assert decide(GOOD, thresholds) == ("ACCEPT", "good quality")


def test_numpy_true_flag_is_accepted(thresholds):
    assert decide({**GOOD, "valid": np.True_}, thresholds)[0] == "ACCEPT"


# --- defect 1: zero-pixel ROI with valid=True was accepted
@pytest.mark.parametrize("px", [0, 1, 199, None, float("nan"), "5000", -10])
def test_zero_or_tiny_or_bad_tissue_px_rejects(thresholds, px):
    assert decide({**GOOD, "tissue_px": px}, thresholds)[0] == "REJECT"


def test_missing_tissue_px_rejects(thresholds):
    q = dict(GOOD); del q["tissue_px"]
    assert decide(q, thresholds)[0] == "REJECT"


# --- defect 2: np.bool_(False) validity flag was accepted
def test_numpy_false_flag_rejects(thresholds):
    assert decide({**GOOD, "valid": np.False_}, thresholds)[0] == "REJECT"


# --- defect 3: missing validity flag was accepted
def test_missing_valid_flag_rejects(thresholds):
    q = dict(GOOD); del q["valid"]
    a, why = decide(q, thresholds)
    assert a == "REJECT" and "validity" in why


@pytest.mark.parametrize("flag", [1, "True", "yes", None, 0.0])
def test_non_boolean_valid_flag_rejects(thresholds, flag):
    assert decide({**GOOD, "valid": flag}, thresholds)[0] == "REJECT"


# --- defect 4: inconsistent thresholds were accepted
@pytest.mark.parametrize("change", [
    {"G_ACCEPT": 0.5, "G_MAX": 0.2},           # accept limit above maximum
    {"G_MAX": 1.5},                            # glare share cannot exceed 1
    {"G_ACCEPT": -0.1},
    {"B_FIX_MIN": 60.0, "B_LOW": 44.0},        # fix floor above dark limit
    {"B_LOW": 140.0},
    {"S_LOW": -1.0},
])
def test_inconsistent_thresholds_reject(thresholds, change):
    a, why = decide(GOOD, {**thresholds, **change})
    assert a == "REJECT" and "fail-safe" in why


# --- defect 5: a string threshold raised TypeError
@pytest.mark.parametrize("bad", ["7.18", None, True, float("nan"), float("inf"), [7.18]])
def test_non_numeric_threshold_rejects_without_raising(thresholds, bad):
    a, why = decide(GOOD, {**thresholds, "S_LOW": bad})
    assert a == "REJECT" and "fail-safe" in why


@pytest.mark.parametrize("key", ["glare_share", "brightness", "sharpness"])
def test_string_quality_value_rejects(thresholds, key):
    assert decide({**GOOD, key: str(GOOD[key])}, thresholds)[0] == "REJECT"


def test_thresholds_not_a_dict_rejects():
    assert decide(GOOD, None)[0] == "REJECT"
    assert decide(GOOD, [1, 2, 3])[0] == "REJECT"


def test_decide_never_raises_on_garbage():
    for q, T in [(object(), object()), ("q", "T"), (GOOD, {"G_ACCEPT": object()})]:
        a, _ = decide(q, T)
        assert a == "REJECT"


# --- defect 6: a negative temperature reversed probabilities
@pytest.mark.parametrize("T", [-1.0, 0.0, float("nan"), float("inf"), "2", None, True])
def test_bad_temperature_raises(T):
    with pytest.raises(cal.CalibrationInputError):
        cal.apply_temperature([0.2, 0.8], T)


def test_valid_temperature_keeps_order():
    p = np.array([0.1, 0.4, 0.9])
    out = cal.apply_temperature(p, 2.0)
    assert np.all(np.diff(out) > 0)


# --- defect 7: out-of-range probabilities were silently clipped
@pytest.mark.parametrize("p", [[1.7], [-0.2], [0.5, float("nan")], [float("inf")], []])
def test_out_of_range_probability_raises(p):
    with pytest.raises(cal.CalibrationInputError):
        cal.apply_temperature(p, 1.5)


def test_exact_zero_and_one_are_allowed():
    out = cal.apply_temperature([0.0, 1.0], 1.5)
    assert np.all(np.isfinite(out)) and out[0] < 0.5 < out[1]


def test_bad_labels_raise():
    with pytest.raises(cal.CalibrationInputError):
        cal.fit_temperature([0.2, 0.7], [0, 2])
