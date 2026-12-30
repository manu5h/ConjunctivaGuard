"""Before / after demo of the fail-safe fix (for the supervisor meeting).

Runs the PoC router (copied exactly from notebook 06) and the new router on the
same inputs. Usage:  python scripts/demo_bug_fix.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from conjunctivaguard.quality import quality_profile   # noqa: E402
from conjunctivaguard.router import decide             # noqa: E402

T = {"G_ACCEPT": 0.0174, "G_MAX": 0.2, "B_LOW": 44.3689, "B_FIX_MIN": 25.3552, "S_LOW": 7.1833}


def poc_decide(q, T):
    """The PoC version (notebook 06), kept here only to show the old behaviour."""
    g, b, s = q["glare_share"], q["brightness"], q["sharpness"]
    glare, dark = g > T["G_ACCEPT"], b < T["B_LOW"]
    blur = (s == s) and s < T["S_LOW"]
    if not (glare or dark or blur):
        return "ACCEPT", "good quality"
    return "OTHER", ""


nan = float("nan")
GOOD = {"glare_share": 0.0, "brightness": 60.0, "sharpness": 10.0, "tissue_px": 5000, "valid": True}
nogood = dict(GOOD); del nogood["valid"]
empty = quality_profile(np.zeros((50, 50, 3), np.uint8), np.zeros((50, 50), bool))
cases = [
    ("Valid good photo", GOOD),
    ("Unknown sharpness (NaN)", {**GOOD, "sharpness": nan}),
    ("All quality values NaN", {**GOOD, "glare_share": nan, "brightness": nan, "sharpness": nan}),
    ("Empty eyelid mask", empty),
    # v0.3 (DEC-003): defects found in the 21 Dec review
    ("Zero-pixel ROI, valid=True", {**GOOD, "tissue_px": 0}),
    ("valid = np.False_", {**GOOD, "valid": np.False_}),
    ("Missing validity flag", nogood),
    ("Inconsistent thresholds", (GOOD, {**T, "G_ACCEPT": 0.5})),
    ("String threshold", (GOOD, {**T, "S_LOW": "7.18"})),
]
print(f"{'Case':28s} | {'PoC (before)':14s} | v0.3 (after)")
print("-" * 90)
for name, q in cases:
    q, TT = q if isinstance(q, tuple) else (q, T)
    try:
        old = poc_decide(q, TT)[0]
    except Exception as e:  # noqa: BLE001
        old = f"CRASH {type(e).__name__}"
    new, why = decide(q, TT)
    print(f"{name:28s} | {old:14s} | {new}  ({why})")
