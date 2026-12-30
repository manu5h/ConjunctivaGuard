"""M8 router (rule-based version) with fail-closed input contracts.

Rule: missing, malformed or inconsistent information can never lead to ACCEPT
or CORRECT. It always leads to REJECT, and decide() never raises.

v0.3 (DEC-003) closes the defects found in the 21 Dec review:
  - profile must carry valid=True explicitly (missing flag, np.False_, "True" etc. reject)
  - tissue_px must be present and >= MIN_TISSUE_PX (zero-pixel ROI rejects)
  - quality values and thresholds must be real numbers (no str, bool, None, NaN, inf)
  - thresholds must be in range and mutually consistent (G_ACCEPT <= G_MAX, B_FIX_MIN <= B_LOW)
  - any unexpected exception inside the decision is converted to REJECT
"""
import numbers

import numpy as np

from .quality import MIN_TISSUE_PX

REQUIRED = ("glare_share", "brightness", "sharpness")
REQUIRED_T = ("G_ACCEPT", "G_MAX", "B_LOW", "B_FIX_MIN", "S_LOW")


def is_real_number(x):
    """True only for finite int/float numbers (numpy included). bool and str are not numbers here."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        return False
    return bool(np.isfinite(float(x)))


def is_true_flag(x):
    """True only for Python True or numpy True (never for 1, 'True', None, np.False_)."""
    return isinstance(x, (bool, np.bool_)) and bool(x) is True


def check_thresholds(T):
    """Return None if the thresholds are usable, otherwise the reason they are not."""
    if not isinstance(T, dict):
        return "no thresholds"
    for k in REQUIRED_T:
        if not is_real_number(T.get(k)):
            return f"threshold '{k}' is missing or not a number"
    if not 0.0 <= T["G_ACCEPT"] <= T["G_MAX"] <= 1.0:
        return "glare thresholds inconsistent (need 0 <= G_ACCEPT <= G_MAX <= 1)"
    if not 0.0 <= T["B_FIX_MIN"] <= T["B_LOW"] <= 100.0:
        return "brightness thresholds inconsistent (need 0 <= B_FIX_MIN <= B_LOW <= 100)"
    if T["S_LOW"] < 0:
        return "sharpness threshold is negative"
    return None


def check_inputs(q, T):
    """Return None if the inputs are usable, otherwise the reason they are not."""
    if not isinstance(q, dict):
        return "no quality profile"
    if "valid" not in q:
        return "quality profile has no validity flag"
    if not is_true_flag(q["valid"]):
        return "invalid quality profile: " + str(q.get("invalid_reason") or "valid flag is not True")
    px = q.get("tissue_px")
    if not is_real_number(px) or px < MIN_TISSUE_PX:
        return f"eyelid area missing or too small (tissue_px={px!r}, need >= {MIN_TISSUE_PX})"
    for k in REQUIRED:
        if not is_real_number(q.get(k)):
            return f"quality value '{k}' is missing or not a number"
    if not 0.0 <= q["glare_share"] <= 1.0:
        return "glare_share is outside 0-1"
    if not 0.0 <= q["brightness"] <= 100.0:
        return "brightness is outside 0-100"
    if q["sharpness"] < 0:
        return "sharpness is negative"
    return check_thresholds(T)


def _decide(q, T):
    problem = check_inputs(q, T)
    if problem:
        return "REJECT", "fail-safe: " + problem
    g, b, s = float(q["glare_share"]), float(q["brightness"]), float(q["sharpness"])
    glare, dark, blur = g > T["G_ACCEPT"], b < T["B_LOW"], s < T["S_LOW"]
    if not (glare or dark or blur):
        return "ACCEPT", "good quality"
    if blur:
        return "REJECT", "too blurry: blur cannot be fixed safely"
    if glare and g > T["G_MAX"]:
        return "REJECT", f"glare covers {100 * g:.0f}% of the eyelid (more than g_max {100 * T['G_MAX']:.0f}%)"
    if dark:
        # v0.2: the naive brightness fix is off (it changed eyelid colour by ~20 dE00).
        return "REJECT", "too dark: no colour-safe exposure fix yet"
    return "CORRECT?", "glare"


def decide(q, T):
    """Rule-based A/C/R. Returns (action, reason). Never raises.

    action is 'ACCEPT', 'REJECT' or 'CORRECT?' (a correction candidate; the final
    Correct needs the colour check and a new prediction, see repair.py).
    """
    try:
        return _decide(q, T)
    except Exception as e:  # noqa: BLE001  fail closed on anything unexpected
        return "REJECT", f"fail-safe: unexpected error ({type(e).__name__})"
