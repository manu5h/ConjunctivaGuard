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
empty = quality_profile(np.zeros((50, 50, 3), np.uint8), np.zeros((50, 50), bool))
cases = [
    ("Valid good photo", {"glare_share": 0.0, "brightness": 60.0, "sharpness": 10.0}),
    ("Unknown sharpness (NaN)", {"glare_share": 0.0, "brightness": 60.0, "sharpness": nan}),
    ("All quality values NaN", {"glare_share": nan, "brightness": nan, "sharpness": nan}),
    ("Empty eyelid mask", empty),
]
print(f"{'Case':28s} | {'PoC (before)':14s} | v0.2 (after)")
print("-" * 90)
for name, q in cases:
    old = poc_decide(q, T)[0]
    new, why = decide(q, T)
    print(f"{name:28s} | {old:14s} | {new}  ({why})")
