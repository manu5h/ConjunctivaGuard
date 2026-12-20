import numpy as np

from conjunctivaguard.repair import fix_glare, correct_glare, colour_change


def _with_glare(rgb, box):
    g = rgb.copy()
    y0, y1, x0, x1 = box
    g[y0:y1, x0:x1] = 255
    return g


def test_untouched_pixels_are_identical(eyelid):
    rgb, t = eyelid
    g = _with_glare(rgb, (55, 65, 95, 105))
    out, m = fix_glare(g, t)
    keep = t & ~m
    assert np.array_equal(out[keep], g[keep])
    assert out[m].mean() < 250            # the white patch was filled


def test_small_glare_passes_the_gate(eyelid):
    rgb, t = eyelid
    rec = correct_glare(_with_glare(rgb, (55, 65, 95, 105)), t, g_max=0.2)
    assert rec["ok"] and rec["dE_untouched"] == 0.0


def test_large_glare_is_refused(eyelid):
    rgb, t = eyelid
    rec = correct_glare(_with_glare(rgb, (20, 100, 30, 170)), t, g_max=0.2)
    assert rec["ok"] is False and "g_max" in rec["reason"]


def test_nothing_to_repair_is_refused(eyelid):
    rgb, t = eyelid
    assert correct_glare(rgb, t, g_max=0.2)["ok"] is False


def test_colour_gate_refuses_a_colour_change(eyelid):
    rgb, t = eyelid
    rec = correct_glare(_with_glare(rgb, (55, 65, 95, 105)), t, g_max=0.2, epsilon=-1.0)
    assert rec["ok"] is False and "epsilon" in rec["reason"]


def test_colour_change_empty_zone_is_nan(eyelid):
    rgb, t = eyelid
    assert np.isnan(colour_change(rgb, rgb, np.zeros_like(t)))
