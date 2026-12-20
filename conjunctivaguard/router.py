"""M8 router (rule-based version) with fail-safe input checks.

Fix for the supervisor's verified defect: in the PoC, a NaN or missing value made
every comparison False, so the photo was ACCEPTED as "good quality".
Rule now: missing or invalid information can never lead to ACCEPT. It leads to REJECT.
"""
import math

REQUIRED = ("glare_share", "brightness", "sharpness")
REQUIRED_T = ("G_ACCEPT", "G_MAX", "B_LOW", "B_FIX_MIN", "S_LOW")


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def check_inputs(q, T):
    """Return None if the inputs are usable, otherwise the reason they are not."""
    if not isinstance(q, dict):
        return "no quality profile"
    if q.get("valid") is False:
        return "invalid quality profile: " + str(q.get("invalid_reason") or "unknown reason")
    for k in REQUIRED:
        if not _finite(q.get(k)):
            return f"quality value '{k}' is missing or not a number"
    g = float(q["glare_share"])
    if not 0.0 <= g <= 1.0:
        return "glare_share is outside 0-1"
    if not 0.0 <= float(q["brightness"]) <= 100.0:
        return "brightness is outside 0-100"
    if float(q["sharpness"]) < 0:
        return "sharpness is negative"
    for k in REQUIRED_T:
        if not _finite(T.get(k) if isinstance(T, dict) else None):
            return f"threshold '{k}' is missing"
    return None


def decide(q, T):
    """Rule-based A/C/R. Returns (action, reason).

    action is 'ACCEPT', 'REJECT' or 'CORRECT?' (a correction candidate; the final
    Correct needs the colour check and a new prediction, see repair.py).
    """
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
        # v0.2: the naive brightness fix is switched off (it changed eyelid colour by ~20 dE00
        # and broke correct answers), so a dark photo is not a correction candidate any more.
        return "REJECT", "too dark: no colour-safe exposure fix yet"
    return "CORRECT?", "glare"
