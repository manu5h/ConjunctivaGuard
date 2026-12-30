# Changelog

## v0.3 (30 December 2026): DEC-003 fail-closed contracts

**Fixed (defects from the 21 Dec review; each has a regression test in `tests/test_contracts_dec003.py`)**
- Zero-pixel ROI with `valid=True` was accepted → `tissue_px` must be a number ≥ 200, else Reject.
- `valid=np.False_` was accepted → the flag must be exactly `True` / `np.True_`.
- Missing validity flag was accepted → Reject.
- Inconsistent thresholds were accepted → need 0 ≤ G_ACCEPT ≤ G_MAX ≤ 1, 0 ≤ B_FIX_MIN ≤ B_LOW ≤ 100, S_LOW ≥ 0.
- String threshold raised `TypeError` → quality values and thresholds must be real numbers (no str, bool, None, NaN, inf); `decide()` never raises.
- Negative temperature reversed probabilities → `CalibrationInputError` unless T is finite and > 0.
- Out-of-range probability was silently clipped → `CalibrationInputError` for values outside [0, 1], NaN or inf (exact 0 and 1 allowed).

## v0.2 (December 2026): after supervisor review

**Fixed**
- Router fail-safe: a NaN, missing, infinite or out-of-range quality value, a missing threshold, or an empty / too-small eyelid mask now gives **Reject** (in the PoC these gave Accept).
- Quality profile reports `valid` and `invalid_reason`.

**Changed**
- Shared code moved from the notebooks into the `conjunctivaguard/` package (one copy of each function).
- Naive brightness fix (`fix_dark`) removed: it changed eyelid colour by about 20 ΔE00. Dark photos are rejected for now.
- Glare repair is a candidate that must pass a gate after repair: repair area ≤ g_max and untouched-tissue ΔE00 ≤ ε.
- Requirements pinned.

**Added**
- `calibration.py`: temperature scaling, ECE, Brier, NLL.
- `risk.py`: first learned risk estimator with group-separated out-of-fold training and risk–coverage (AURC).
- `scripts/run_calibration_and_risk.py`, `scripts/demo_bug_fix.py`.
- 35 pytest tests.

**Results (exploratory, PoC predictions; D01 test split was already viewed in the PoC, nothing tuned on it)**
- Calibration: test ECE 0.269 → 0.045, Brier 0.300 → 0.224; yes/no answers unchanged.
- Risk-based selection vs fixed quality rules at the same coverage (55.6%): accuracy 69.3% (learned risk) and 71.9% (confidence only) vs 62.4% (PoC fixed rules).
- The learned risk model does **not** yet beat confidence-only ranking (AURC difference 95% CI −0.055 to 0.056), and quality features alone do not predict errors (AUROC 0.49). Reason: small development set (60 groups) and weak baseline (specificity 0.45).

**Next**
- Cross-fitted development predictions on train+val groups (Colab GPU), MC-dropout uncertainty, corrected-image risk in the router, remaining damage types, baselines and ablations.
