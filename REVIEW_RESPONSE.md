# Response to supervisor review (6 December 2026)

Version: v0.2, 20 December 2026. Student: Manusha Upekshana (W1998738 / 20221575).

This file maps each finding from the review (Prompts 01–04) to what changed and where the evidence is.
Functional requirement IDs are the consolidated FR01–FR15 from Prompt 01.
**Planned work is listed as planned; it is not claimed as done.**

## How to check (laptop CPU, no GPU, no images needed)

```
pip install -r requirements.txt
python -m pytest -v                      # 35 tests
python scripts/demo_bug_fix.py           # PoC vs v0.2 router on the failed cases
python scripts/run_calibration_and_risk.py
```

Saved outputs from the student's laptop: `results/test_report.txt`, `results/demo_bug_fix.txt`,
`results/dec_calibration_risk.json`, `results/dec_risk_coverage.csv`.

The notebooks in `poc/notebooks/` are the **frozen November PoC record** (kept unchanged as evidence).
The current code is the `conjunctivaguard/` package; the notebooks' old copies of `quality_profile()` and `decide()` are superseded by it.

## 1. Verified defects from the review

| Review finding | Status | What changed | Evidence |
|---|---|---|---|
| `decide()` accepted NaN sharpness, all-NaN values and an empty ROI (tests T03–T05 failed) | **Fixed** | `router.check_inputs()` runs before any rule: missing, NaN, infinite or out-of-range values, a missing threshold or an invalid quality profile give **Reject** with a reason | `conjunctivaguard/router.py`; `tests/test_router.py` (first three tests are the failed cases); `results/demo_bug_fix.txt` |
| `quality_profile()` returned values for an empty / too-small ROI | **Fixed** | Returns `valid=False` and NaN values with `invalid_reason` when the eyelid has fewer than 200 pixels, shapes do not match, or sharpness cannot be measured | `conjunctivaguard/quality.py`; `tests/test_quality.py` |
| Correct was recorded before the corrected image was re-predicted | **Partly fixed** | Router now returns only a correction *candidate* (`CORRECT?`); `repair.correct_glare()` gates the candidate. Re-prediction and corrected-image risk before the final decision are planned (T24–T27) | `conjunctivaguard/router.py`, `conjunctivaguard/repair.py` |
| Naive brightness correction changed eyelid colour (~20 ΔE00) and damaged correct predictions (31 damaged vs 11 recovered) | **Fixed (removed)** | `fix_dark()` removed; dark photos are rejected until a colour-safe exposure method is validated | `conjunctivaguard/router.py`; `tests/test_router.py::test_dark_is_rejected_now_that_brightness_fix_is_off` |
| Colour-preservation gate not enforced; ΔE00 measured before later transformations | **Fixed for glare** | `correct_glare()` measures untouched-tissue ΔE00 **after** the repair and refuses the candidate if ΔE00 > ε, repair area > g_max, nothing to repair, or the measurement is invalid. ε is a provisional 1.0, to be selected on development data (T26) | `conjunctivaguard/repair.py`; `tests/test_repair.py` |
| `quality_profile()` duplicated in notebooks 05 and 06; no package; no tests | **Fixed** | Shared package `conjunctivaguard/` (quality, router, repair, damage, calibration, risk); 35 pytest tests | `conjunctivaguard/`, `tests/` |
| Unpinned dependencies | **Fixed** | `requirements.txt` pinned (laptop); `requirements-colab.txt` for GPU notebooks | `requirements.txt` |

## 2. Missing core functionality (FR06, FR07)

| Requirement | Status | What exists | Evidence / result |
|---|---|---|---|
| FR06 calibration | **Implemented (temperature scaling)** | `calibration.py`: temperature fitted on the validation split only; ECE, Brier, NLL | T = 6.40. Test ECE 0.269 → 0.045, Brier 0.300 → 0.224, NLL 1.55 → 0.64. Yes/no answers unchanged (checked). `results/dec_calibration_risk.json` |
| FR06 uncertainty (MC dropout) | **Not done** | Entropy of the calibrated probability is used as a **placeholder** feature | Planned T16 (Colab GPU) |
| FR07 learned risk estimator | **First version implemented** | `risk.py`: logistic regression on quality + calibrated probability + uncertainty + margin; error target built offline from labels; labels never an input; `GroupKFold` with an assertion that photo groups do not cross folds | See section 3 |

## 3. Results of the first risk model (exploratory, reported honestly)

Development = validation split only (60 photo groups × 10 versions = 600 rows). Test = 750 rows, used once for reporting.
**Limitation:** the D01 test split was already viewed in the PoC; nothing here was tuned on it, but results are exploratory.

| Method (test) | Error AUROC | AURC | Accuracy at 55.6% coverage |
|---|---|---|---|
| Confidence only (calibrated margin) | 0.608 | 0.281 | 71.9% |
| Learned risk v1 (quality + confidence) | 0.588 | 0.286 | 69.3% |
| Quality only (learned) | 0.488 | 0.387 | 63.5% |
| Random (reference) | 0.471 | 0.371 | 62.1% |
| PoC fixed-rule A/C/R (for reference, includes corrections) | – | – | 62.4% |

- Risk-based selection beats the PoC fixed rules at the same coverage.
- **The learned model does not yet beat confidence alone**: AURC difference 95% CI −0.055 to 0.056 (group bootstrap, 1,000 repeats).
- **Quality features alone do not predict errors** (AUROC 0.49; out-of-fold development AUROC 0.43). This is a negative finding for RQ1 with the current baseline.
- Likely causes: small development set (60 groups); weak baseline (specificity 0.45). Planned fix: cross-fitted predictions on train + val groups (T15) and MC dropout (T16).

## 4. Not yet done (planned, with tracker task IDs)

| Item | FR | Task |
|---|---|---|
| Integrate LinkNet masks into the pipeline; mask reliability gate beyond area | FR02 | T09–T10 |
| Colour cast, clipping, usable-tissue features | FR05 | T11–T12 |
| Remaining 5 damage types and 3 combinations | FR03 | T13–T14 |
| Cross-fitted development predictions; MC dropout | FR04, FR06, FR07 | T15–T16 |
| Corrected-image prediction and risk before routing; risk-based A/C/R with τ | FR07, FR11, FR12 | T24–T28 |
| Versioned decision records | FR13 | T30 |
| E1–E3, ablations, matched-coverage comparison with group CIs | FR14 | T33–T37 |
| Locked D02 evaluation script (built, not run) | FR15 | T38 |
| Model checkpoint hashes; clean-install run; latency | FR04, NFR | T02, T39 |

## 5. Use of AI assistance

The v0.2 code was developed with an AI assistant (Claude, Anthropic) as a coding and learning aid, as declared in the proposal.
The student ran every script and test on his own laptop, checked the outputs, and is responsible for the work and its conclusions.
