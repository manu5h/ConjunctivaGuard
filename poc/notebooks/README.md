# PoC notebooks (frozen record, November 2026)

These six notebooks are the proof of concept as run in Google Colab, 18–22 November 2026, saved with their outputs.
They are kept **unchanged** as evidence of the PoC results.

They are **superseded** by the `conjunctivaguard/` package (v0.2, December 2026):

- `quality_profile()` (notebooks 05 and 06) → `conjunctivaguard/quality.py`, now with a validity check
- `decide()` (notebook 06) → `conjunctivaguard/router.py`, now fail-safe (the NaN / empty-ROI Accept defect is fixed)
- `fix_glare()`, `colour_change()` (notebook 06) → `conjunctivaguard/repair.py`, with a colour and area gate after repair
- `fix_dark()` (notebook 06) → removed (it changed eyelid colour by about 20 ΔE00)
- damage functions (notebook 04) → `conjunctivaguard/damage.py`

See `REVIEW_RESPONSE.md` in the repository root.
