"""M9 damage generator (moved from notebook 04, unchanged logic).

Same photo + same damage + same level = same result every run (fixed seed from the name).
"""
import zlib
import numpy as np
import cv2

LEVELS = ["mild", "moderate", "severe"]
DAMAGES = ["glare", "blur", "dark"]
GLARE_COVER = {"mild": 0.05, "moderate": 0.15, "severe": 0.30}
BLUR_SIGMA = {"mild": 1.0, "moderate": 2.0, "severe": 4.0}
DARK_FACTOR = {"mild": 0.75, "moderate": 0.50, "severe": 0.30}


def seed_for(file, damage, level):
    return zlib.crc32(f"{file}|{damage}|{level}".encode())


def add_glare(rgb, tissue, level, rng):
    ys, xs = np.nonzero(tissue)
    k = rng.integers(len(ys))
    cy, cx = ys[k], xs[k]
    d = np.sqrt((np.arange(rgb.shape[0])[:, None] - cy) ** 2 + (np.arange(rgb.shape[1])[None, :] - cx) ** 2)
    target = max(1, int(GLARE_COVER[level] * tissue.sum()))
    radius = np.sort(d[tissue])[target - 1]
    w = np.clip((radius - d) / 2.0 + 0.5, 0, 1) * tissue
    white = np.array([255.0, 252.0, 248.0])
    return rgb * (1 - w[..., None]) + white * w[..., None], w > 0.5


def add_blur(rgb, tissue, level, rng=None):
    a = tissue.astype(np.float32)
    s = BLUR_SIGMA[level]
    num = cv2.GaussianBlur(rgb * a[..., None], (0, 0), s)
    den = cv2.GaussianBlur(a, (0, 0), s)[..., None]
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), rgb), None


def add_dark(rgb, tissue, level, rng):
    out = rgb * DARK_FACTOR[level]
    out = out + rng.normal(0, 2.0 + 6.0 * (1 - DARK_FACTOR[level]), rgb.shape)
    return out, None


FUNCS = {"glare": add_glare, "blur": add_blur, "dark": add_dark}


def damage(rgb, tissue, file, kind, level):
    rng = np.random.default_rng(seed_for(file, kind, level))
    out, gmask = FUNCS[kind](np.asarray(rgb, np.float32), np.asarray(tissue, bool), level, rng)
    out = np.clip(out, 0, 255)
    out[~np.asarray(tissue, bool)] = 0
    return out.astype(np.uint8), gmask
