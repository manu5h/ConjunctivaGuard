import numpy as np

from conjunctivaguard.quality import quality_profile


def test_normal_eyelid_is_valid_and_finite(eyelid):
    q = quality_profile(*eyelid)
    assert q["valid"] is True
    assert all(np.isfinite(q[k]) for k in ("glare_share", "brightness", "sharpness"))
    assert q["glare_share"] == 0.0


def test_empty_mask_is_invalid():
    q = quality_profile(np.zeros((40, 40, 3), np.uint8), np.zeros((40, 40), bool))
    assert q["valid"] is False and np.isnan(q["brightness"])


def test_tiny_mask_is_invalid(eyelid):
    rgb, _ = eyelid
    t = np.zeros(rgb.shape[:2], bool)
    t[10:15, 10:15] = True
    assert quality_profile(rgb, t)["valid"] is False


def test_shape_mismatch_is_invalid(eyelid):
    rgb, t = eyelid
    assert quality_profile(rgb, t[:-5])["valid"] is False


def test_glare_raises_glare_share(eyelid):
    rgb, t = eyelid
    g = rgb.copy()
    g[50:70, 90:110] = 255
    assert quality_profile(g, t)["glare_share"] > 0.03


def test_darkness_lowers_brightness_but_not_much_sharpness(eyelid):
    rgb, t = eyelid
    q0 = quality_profile(rgb, t)
    q1 = quality_profile((rgb * 0.5).astype(np.uint8), t)
    assert q1["brightness"] < q0["brightness"] - 10
    assert abs(q1["sharpness"] - q0["sharpness"]) / q0["sharpness"] < 0.25
