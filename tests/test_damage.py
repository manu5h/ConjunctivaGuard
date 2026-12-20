import numpy as np
import pytest

from conjunctivaguard.damage import damage, DAMAGES, LEVELS


@pytest.mark.parametrize("kind", DAMAGES)
def test_same_seed_gives_identical_output(eyelid, kind):
    rgb, t = eyelid
    a, _ = damage(rgb, t, "x.png", kind, "moderate")
    b, _ = damage(rgb, t, "x.png", kind, "moderate")
    assert np.array_equal(a, b)


def test_background_stays_black(eyelid):
    rgb, t = eyelid
    for kind in DAMAGES:
        for lv in LEVELS:
            out, _ = damage(rgb, t, "x.png", kind, lv)
            assert out[~t].max() == 0


def test_glare_cover_grows_with_level(eyelid):
    rgb, t = eyelid
    shares = [damage(rgb, t, "x.png", "glare", lv)[1].sum() / t.sum() for lv in LEVELS]
    assert shares[0] < shares[1] < shares[2]
