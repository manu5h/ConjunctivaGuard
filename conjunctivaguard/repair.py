"""M7 correction with a colour-safety gate (glare only).

v0.2 changes:
- the naive brightness fix (fix_dark) is removed: it moved eyelid colour by about 20 dE00;
- correct_glare() returns a candidate, and the gate checks it AFTER the repair:
  only glare pixels may change, untouched eyelid colour must stay within EPSILON,
  and the repaired area must not exceed G_MAX.
"""
import numpy as np
import cv2
from skimage.color import rgb2lab, deltaE_ciede2000

from .quality import glare_mask

EPSILON = 1.0    # max mean dE00 allowed on untouched eyelid pixels (to be chosen on validation)


def fix_glare(rgb, tissue):
    """Telea inpainting of the glare area; every other pixel stays the same."""
    tissue = np.asarray(tissue).astype(bool)
    m = cv2.dilate(glare_mask(rgb, tissue).astype(np.uint8), np.ones((3, 3), np.uint8)) & tissue.astype(np.uint8)
    work = rgb.astype(np.uint8).copy()
    healthy = tissue & ~m.astype(bool)
    if healthy.sum() > 0:
        work[~tissue] = work[healthy].mean(axis=0).astype(np.uint8)
    out = cv2.inpaint(work, m * 255, 5, cv2.INPAINT_TELEA)
    out[~tissue] = 0
    return out, m.astype(bool)


def colour_change(a, b, zone):
    """Mean CIEDE2000 difference between two pictures on the given pixels (NaN if none)."""
    zone = np.asarray(zone).astype(bool)
    if zone.sum() == 0:
        return float("nan")
    la = rgb2lab(a.astype(np.uint8)[zone][None])
    lb = rgb2lab(b.astype(np.uint8)[zone][None])
    return float(deltaE_ciede2000(la, lb).mean())


def correct_glare(rgb, tissue, g_max, epsilon=EPSILON):
    """Try a glare repair and check it. Returns a dict with ok (bool), reason and the image.

    The candidate is refused (ok=False) when the repair area is too big, when the
    untouched-tissue colour changed more than epsilon, or when a check cannot be measured.
    """
    tissue = np.asarray(tissue).astype(bool)
    out, repaired = fix_glare(rgb, tissue)
    area = int(tissue.sum())
    rec = {"ok": False, "image": out, "repair_mask": repaired,
           "repair_share": float(repaired.sum() / area) if area else float("nan"),
           "dE_untouched": float("nan"), "reason": ""}
    if area == 0:
        rec["reason"] = "no eyelid"
        return rec
    if repaired.sum() == 0:
        rec["reason"] = "nothing to repair"
        return rec
    if rec["repair_share"] > g_max:
        rec["reason"] = f"repair area {100 * rec['repair_share']:.0f}% > g_max"
        return rec
    untouched = tissue & ~repaired
    rec["dE_untouched"] = colour_change(rgb, out, untouched)
    if not np.isfinite(rec["dE_untouched"]):
        rec["reason"] = "untouched colour could not be measured"
        return rec
    if rec["dE_untouched"] > epsilon:
        rec["reason"] = f"untouched colour changed {rec['dE_untouched']:.2f} dE00 > epsilon {epsilon}"
        return rec
    rec["ok"] = True
    rec["reason"] = "glare repaired; untouched colour kept"
    return rec
