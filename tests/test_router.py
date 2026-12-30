"""Router tests. The first three are the supervisor's failed cases (they returned ACCEPT before v0.2)."""
import numpy as np

from conjunctivaguard.quality import quality_profile
from conjunctivaguard.router import decide

GOOD = {"glare_share": 0.0, "brightness": 60.0, "sharpness": 10.0,
        "tissue_px": 5000, "valid": True, "invalid_reason": None}   # complete profile (v0.3 contract)
NAN = float("nan")


def test_unknown_sharpness_is_rejected(thresholds):            # was: ACCEPT (bug)
    a, why = decide({**GOOD, "sharpness": NAN}, thresholds)
    assert a == "REJECT" and "fail-safe" in why


def test_all_values_invalid_is_rejected(thresholds):           # was: ACCEPT (bug)
    a, _ = decide({"glare_share": NAN, "brightness": NAN, "sharpness": NAN}, thresholds)
    assert a == "REJECT"


def test_empty_eyelid_is_rejected(thresholds):                 # was: ACCEPT (bug)
    rgb = np.zeros((50, 50, 3), np.uint8)
    q = quality_profile(rgb, np.zeros((50, 50), bool))
    assert decide(q, thresholds)[0] == "REJECT"


def test_good_photo_is_accepted(thresholds):
    assert decide(GOOD, thresholds) == ("ACCEPT", "good quality")


def test_excessive_glare_is_rejected(thresholds):
    assert decide({**GOOD, "glare_share": 0.35}, thresholds)[0] == "REJECT"


def test_small_glare_is_a_correction_candidate(thresholds):
    assert decide({**GOOD, "glare_share": 0.05}, thresholds)[0] == "CORRECT?"


def test_blur_is_rejected(thresholds):
    assert decide({**GOOD, "sharpness": 3.0}, thresholds)[0] == "REJECT"


def test_dark_is_rejected_now_that_brightness_fix_is_off(thresholds):
    assert decide({**GOOD, "brightness": 35.0}, thresholds)[0] == "REJECT"


def test_missing_keys_none_and_text_are_rejected(thresholds):
    for q in ({}, None, {"glare_share": 0.0}, {**GOOD, "brightness": None}, {**GOOD, "sharpness": "abc"}):
        assert decide(q, thresholds)[0] == "REJECT"


def test_out_of_range_values_are_rejected(thresholds):
    for q in ({**GOOD, "glare_share": 1.5}, {**GOOD, "brightness": -3}, {**GOOD, "sharpness": -1}):
        assert decide(q, thresholds)[0] == "REJECT"


def test_missing_threshold_is_rejected(thresholds):
    del thresholds["S_LOW"]
    assert decide(GOOD, thresholds)[0] == "REJECT"


def test_infinite_value_is_rejected(thresholds):
    assert decide({**GOOD, "brightness": float("inf")}, thresholds)[0] == "REJECT"
