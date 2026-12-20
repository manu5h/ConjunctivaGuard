"""M3 quality profiler: measures glare, brightness and sharpness ONLY on the eyelid.

Moved here from notebooks 05 and 06 (it was copied in both).
New in v0.2: a validity check. If the eyelid area is missing or too small,
the profile says valid=False and the numbers are NaN, so the router can reject it.
"""
import numpy as np
import cv2
from PIL import Image

MIN_TISSUE_PX = 200      # fewer eyelid pixels than this = no reliable measurement


def _grain_constants():
    # how pure grain (random dots) shows up in our measurements, worked out once on fake noise
    n = np.random.default_rng(0).normal(0, 1, (256, 256)).astype(np.float32)
    hp = n - cv2.GaussianBlur(n, (0, 0), 1.0)
    s = cv2.GaussianBlur(n, (0, 0), 1.5)
    g2 = cv2.Sobel(s, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(s, cv2.CV_32F, 0, 1) ** 2
    return float(np.median(np.abs(hp)) * 1.4826), float(g2[8:-8, 8:-8].mean())


GRAIN_HP, GRAIN_GRAD = _grain_constants()


def load_rgba(path):
    """Photo as (rgb, tissue mask). The eyelid is where the PNG is not see-through."""
    im = np.asarray(Image.open(path).convert("RGBA"))
    return im[..., :3], im[..., 3] > 0


def glare_mask(rgb, tissue):
    """Almost-white, almost-colourless pixels on the eyelid."""
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    return tissue.astype(bool) & (rgb.min(axis=2) > 225) & (hsv[..., 1] < 40)


def _invalid(reason, tissue_px):
    nan = float("nan")
    return {"glare_share": nan, "brightness": nan, "sharpness": nan,
            "tissue_px": int(tissue_px), "valid": False, "invalid_reason": reason}


def quality_profile(rgb, tissue):
    """Return the quality profile of one eyelid photo.

    Keys: glare_share (0-1), brightness (0-100), sharpness, tissue_px,
    valid (bool), invalid_reason (str or None).
    """
    rgb = np.asarray(rgb)
    t = np.asarray(tissue).astype(bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or t.shape != rgb.shape[:2]:
        return _invalid("image and mask shapes do not match", t.sum() if t.ndim == 2 else 0)
    rgb = rgb.astype(np.uint8)
    area = int(t.sum())
    if area < MIN_TISSUE_PX:
        return _invalid(f"eyelid area too small ({area} px < {MIN_TISSUE_PX})", area)

    # 1) glare share
    glare = glare_mask(rgb, t)
    glare_share = glare.sum() / area
    # 2) brightness (glare left out)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    good = t & ~glare
    if good.sum() < 20:
        good = t
    brightness = float(lab[..., 0][good].mean()) * 100 / 255
    # 3) sharpness: grain removed, divided by brightness, glare and cut edge skipped
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    inner = cv2.erode(t.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    near_glare = cv2.dilate(glare.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    zone = inner & ~near_glare
    if zone.sum() < 30:
        sharpness = float("nan")
    else:
        hp = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
        grain = float(np.median(np.abs(hp[zone])) * 1.4826) / GRAIN_HP
        energy = (gx ** 2 + gy ** 2)[zone].mean() - GRAIN_GRAD * grain ** 2
        sharpness = float(np.sqrt(max(energy, 0.0)) / (smooth[zone].mean() + 1e-6) * 100)

    q = {"glare_share": float(glare_share), "brightness": brightness, "sharpness": sharpness,
         "tissue_px": area, "valid": True, "invalid_reason": None}
    if not np.isfinite(sharpness):
        q["valid"] = False
        q["invalid_reason"] = "sharpness could not be measured (too little clear eyelid)"
    return q
