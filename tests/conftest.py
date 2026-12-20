import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

T = {"G_ACCEPT": 0.0174, "G_MAX": 0.2, "B_LOW": 44.3689, "B_FIX_MIN": 25.3552, "S_LOW": 7.1833}


@pytest.fixture
def thresholds():
    return dict(T)


@pytest.fixture
def eyelid():
    """A small fake eyelid: pink-red tissue with texture, inside an ellipse; black background."""
    rng = np.random.default_rng(1)
    h, w = 120, 200
    yy, xx = np.mgrid[:h, :w]
    tissue = ((yy - 60) / 45.0) ** 2 + ((xx - 100) / 85.0) ** 2 <= 1.0
    base = np.array([190, 90, 95], np.float32)
    tex = 25 * np.sin(xx / 4.0)[..., None] * np.array([1, 0.6, 0.6]) + rng.normal(0, 4, (h, w, 3))
    rgb = np.clip(base + tex, 0, 255).astype(np.uint8)
    rgb[~tissue] = 0
    return rgb, tissue
