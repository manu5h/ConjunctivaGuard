"""DEC-004 mask reliability tests: invalid, tiny, malformed and implausible masks reject."""
import numpy as np
import pytest

from conjunctivaguard.mask_check import check_mask


def test_normal_eyelid_passes(eyelid):
    rgb, t = eyelid
    r = check_mask(rgb, t, "precut")
    assert r["valid"] is True and r["pieces"] == 1 and r["mask"].sum() == t.sum()


def test_probability_mask_is_accepted_and_thresholded(eyelid):
    rgb, t = eyelid
    prob = np.where(t, 0.9, 0.1)
    assert check_mask(rgb, prob)["valid"] is True


def test_specks_are_removed_not_counted(eyelid):
    rgb, t = eyelid
    m = t.copy(); m[2, 2] = m[2, 197] = True
    r = check_mask(rgb, m)
    assert r["valid"] and r["pieces"] == 1 and not r["mask"][2, 2]


def test_empty_mask_rejects(eyelid):
    rgb, t = eyelid
    r = check_mask(rgb, np.zeros_like(t))
    assert r["valid"] is False and "empty" in r["reason"] and r["mask"] is None


def test_tiny_mask_rejects(eyelid):
    rgb, _ = eyelid
    m = np.zeros(rgb.shape[:2], bool); m[10:20, 10:20] = True
    assert check_mask(rgb, m)["valid"] is False


@pytest.mark.parametrize("bad", ["shape", "3d", "nan", "range", "list"])
def test_malformed_masks_reject(eyelid, bad):
    rgb, t = eyelid
    m = {"shape": t[:-5], "3d": np.dstack([t, t]), "nan": np.where(t, np.nan, 0.0),
         "range": t * 255.0, "list": "not a mask"}[bad]
    assert check_mask(rgb, m)["valid"] is False


def test_whole_image_mask_is_implausible(eyelid):
    rgb, _ = eyelid
    r = check_mask(rgb, np.ones(rgb.shape[:2], bool))
    assert r["valid"] is False and "covers" in r["reason"]


def test_scattered_pieces_reject(eyelid):
    rgb, _ = eyelid
    m = np.zeros(rgb.shape[:2], bool)
    for y in range(5, 115, 25):
        for x in range(5, 195, 40):
            m[y:y + 15, x:x + 25] = True          # 25 equal blobs
    r = check_mask(rgb, m)
    assert r["valid"] is False and "pieces" in r["reason"]


def test_mostly_clipped_eyelid_rejects(eyelid):
    rgb, t = eyelid
    white = rgb.copy(); white[t] = 255
    r = check_mask(white, t)
    assert r["valid"] is False and "usable" in r["reason"]


def test_full_eye_profile_uses_small_area_limits():
    rgb = np.full((384, 288, 3), 120, np.uint8)
    m = np.zeros((384, 288), bool); m[200:215, 100:160] = True   # 900 px = 0.8% of the photo
    assert check_mask(rgb, m, "full_eye")["valid"] is True
    assert check_mask(rgb, m, "precut")["valid"] is False         # too small a share for a strip


def test_unknown_profile_and_garbage_never_raise(eyelid):
    rgb, t = eyelid
    assert check_mask(rgb, t, "selfie")["valid"] is False
    assert check_mask(None, None)["valid"] is False
