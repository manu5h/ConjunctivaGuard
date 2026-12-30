"""DEC-004: mask reliability gate (fail-closed).

Before any quality, risk or anemia number is computed, the eyelid mask must look
like a real eyelid. A mask that is the wrong shape, empty, tiny, implausibly large
or broken into many pieces is REJECTED with a reason, never passed on.

Two input paths use different plausibility limits:
  - "precut":   D01-style eyelid strips, mask = PNG alpha > 0
                (600-file D01 audit, 30 Dec: area 10-48% of image, >=99% in the largest piece)
  - "full_eye": LinkNet (M2) prediction on a full eye photo
                (D03: eyelid is on average 0.8% of the photo; limits are PROVISIONAL until the
                 DEC-005 integration run on D03 validation predictions)
"""
import numpy as np
import cv2

from .quality import MIN_TISSUE_PX

PROFILES = {
    "precut":   {"min_px": MIN_TISSUE_PX, "min_frac": 0.05,  "max_frac": 0.80,
                 "min_largest_share": 0.90, "max_pieces": 3},
    "full_eye": {"min_px": MIN_TISSUE_PX, "min_frac": 0.001, "max_frac": 0.20,
                 "min_largest_share": 0.80, "max_pieces": 3},
}
SPECK_SHARE = 0.01        # pieces smaller than 1% of the mask are specks: removed, not counted
CLIP_HIGH, CLIP_LOW = 250, 5   # channel values treated as clipped (no colour information)
MIN_USABLE_SHARE = 0.50   # at least half the eyelid must be unclipped


def _fail(reason, **info):
    return {"valid": False, "reason": reason, "mask": None, **info}


def check_mask(rgb, mask, profile="precut"):
    """Return a report dict. report['valid'] is True only if every check passes.

    On success report['mask'] is the cleaned boolean mask (specks removed).
    Never raises: anything unexpected becomes valid=False.
    """
    try:
        return _check_mask(rgb, mask, profile)
    except Exception as e:  # noqa: BLE001
        return _fail(f"unexpected error ({type(e).__name__})")


def _check_mask(rgb, mask, profile):
    if profile not in PROFILES:
        return _fail(f"unknown mask profile {profile!r}")
    P = PROFILES[profile]
    rgb = np.asarray(rgb)
    m = np.asarray(mask)

    # 1) geometry: image is HxWx3, mask is HxW and the same size
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        return _fail("image is not an HxWx3 picture")
    if m.ndim != 2 or m.shape != rgb.shape[:2]:
        return _fail(f"mask shape {m.shape} does not match image {rgb.shape[:2]}")

    # 2) values: boolean, 0/1, or probabilities in [0, 1] (thresholded at 0.5)
    if m.dtype == bool:
        t = m
    else:
        mf = m.astype(float)
        if not np.all(np.isfinite(mf)):
            return _fail("mask contains NaN or infinity")
        if mf.min() < 0 or mf.max() > 1:
            return _fail("mask values outside 0-1")
        t = mf > 0.5

    # 3) connected pieces: remove specks, then count real pieces
    raw_px = int(t.sum())
    if raw_px == 0:
        return _fail("mask is empty", tissue_px=0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= SPECK_SHARE * raw_px)[0] + 1
    clean = np.isin(lab, keep)
    kept_areas = areas[keep - 1]
    px = int(clean.sum())
    info = {"tissue_px": px, "area_fraction": px / t.size, "pieces": int(len(kept_areas)),
            "largest_share": float(kept_areas.max() / px) if px else 0.0, "profile": profile}

    # 4) size and plausibility
    if px < P["min_px"]:
        return _fail(f"eyelid too small ({px} px < {P['min_px']})", **info)
    if not P["min_frac"] <= info["area_fraction"] <= P["max_frac"]:
        return _fail(f"eyelid covers {100 * info['area_fraction']:.1f}% of the image "
                     f"(plausible {100 * P['min_frac']:.1f}-{100 * P['max_frac']:.0f}%)", **info)
    if info["pieces"] > P["max_pieces"] or info["largest_share"] < P["min_largest_share"]:
        return _fail(f"mask is broken into pieces ({info['pieces']} pieces, largest "
                     f"{100 * info['largest_share']:.0f}%)", **info)

    # 5) usable pixels: enough eyelid that is not clipped white/black
    px_rgb = rgb.astype(np.uint8)[clean]
    clipped = (px_rgb.max(axis=1) >= CLIP_HIGH) & (px_rgb.min(axis=1) >= CLIP_HIGH - 30) \
        | (px_rgb.max(axis=1) <= CLIP_LOW)
    usable = int((~clipped).sum())
    info["usable_px"], info["usable_share"] = usable, usable / px
    if usable < P["min_px"] or info["usable_share"] < MIN_USABLE_SHARE:
        return _fail(f"too little usable eyelid ({usable} px, {100 * info['usable_share']:.0f}% unclipped)", **info)

    return {"valid": True, "reason": None, "mask": clean, **info}
