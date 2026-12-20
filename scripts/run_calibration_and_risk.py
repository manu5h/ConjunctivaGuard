"""Calibration (M5) and first learned risk model (M6) on the saved PoC predictions.

Runs on a laptop CPU in seconds: it uses poc/results/M4_predictions.csv, no images or GPU.
Development = validation split only (60 photo groups x 12 versions).
The test split is used once at the end, for reporting only (nothing is tuned on it).

Usage:  python scripts/run_calibration_and_risk.py
Writes: results/dec_calibration_risk.json and results/dec_risk_coverage.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from conjunctivaguard import calibration as cal          # noqa: E402
from conjunctivaguard import risk as rk                  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PRED = os.path.join(ROOT, "poc", "results", "M4_predictions.csv")
THR_FILE = os.path.join(ROOT, "poc", "results", "ACR_thresholds.json")
OUT = os.path.join(ROOT, "results")
POC_ACR = {"answer_everything": 1.0, "reject_only": 0.267, "acr_rules": 0.556}  # coverages from PoC
B = 1000                                                  # group bootstrap repeats


def group_boot_ci(df_test, risk_a, risk_b, seed=0):
    """95% CI of AURC(a) - AURC(b) by resampling photo groups (related versions stay together)."""
    rng = np.random.default_rng(seed)
    groups = df_test["group"].to_numpy()
    ug = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
    err = df_test["err"].to_numpy()
    diffs = []
    for _ in range(B):
        pick = np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug), replace=True)])
        diffs.append(rk.risk_coverage(risk_a[pick], err[pick])[2] - rk.risk_coverage(risk_b[pick], err[pick])[2])
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def main():
    df = pd.read_csv(PRED)
    thr = json.load(open(THR_FILE))["THR"]
    val, test = df[df.split == "val"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    assert set(val.group).isdisjoint(set(test.group)), "val and test share photo groups"

    # ---------- M5: temperature scaling (fit on validation only) ----------
    T = cal.fit_temperature(val.p, val.label)
    thr_cal = float(cal.apply_temperature(thr, T))
    out = {"temperature": T, "threshold_raw": thr, "threshold_calibrated": thr_cal, "calibration": {}}
    for name, d in (("val", val), ("test", test)):
        pc = cal.apply_temperature(d.p, T)
        out["calibration"][name] = {
            "n": int(len(d)),
            "ECE_before": cal.ece(d.p, d.label), "ECE_after": cal.ece(pc, d.label),
            "Brier_before": cal.brier(d.p, d.label), "Brier_after": cal.brier(pc, d.label),
            "NLL_before": cal.nll(d.p, d.label), "NLL_after": cal.nll(pc, d.label),
            "same_yes_no_answers": bool(np.array_equal(d.p >= thr, pc >= thr_cal)),
        }

    # ---------- M6: learned risk model ----------
    fill = float(np.nanmedian(val.sharpness))
    for d in (val, test):
        d["p_cal"] = cal.apply_temperature(d.p, T)
        d["err"] = rk.error_target(d.p, d.label, thr)
    Xv = rk.build_features(val, val.p_cal.to_numpy(), thr_cal, fill)
    Xt = rk.build_features(test, test.p_cal.to_numpy(), thr_cal, fill)

    oof_full = rk.oof_risk(Xv, val.err.to_numpy(), val.group.to_numpy(), rk.FEATURES)
    oof_q = rk.oof_risk(Xv, val.err.to_numpy(), val.group.to_numpy(), rk.QUALITY_ONLY)
    m_full = rk.make_model().fit(Xv[rk.FEATURES], val.err)
    m_q = rk.make_model().fit(Xv[rk.QUALITY_ONLY], val.err)

    risks = {
        "learned_risk (quality + confidence)": m_full.predict_proba(Xt[rk.FEATURES])[:, 1],
        "confidence_only (margin)": -Xt["margin"].to_numpy(),
        "quality_only (learned)": m_q.predict_proba(Xt[rk.QUALITY_ONLY])[:, 1],
    }
    rng = np.random.default_rng(0)
    risks["random (reference)"] = rng.random(len(test))
    err_t = test.err.to_numpy()

    out["risk"] = {
        "features": rk.FEATURES,
        "dev_error_rate": float(val.err.mean()), "test_error_rate": float(err_t.mean()),
        "dev_oof_error_AUROC": {"learned_risk": rk.auroc(val.err, oof_full), "quality_only": rk.auroc(val.err, oof_q)},
        "test": {},
        "coefficients": dict(zip(rk.FEATURES, map(float, m_full[-1].coef_[0]))),
    }
    rows = []
    for name, r in risks.items():
        cov, srisk, aurc = rk.risk_coverage(r, err_t)
        out["risk"]["test"][name] = {
            "error_AUROC": rk.auroc(err_t, r), "AURC": aurc,
            "accuracy_at_PoC_coverages": {k: rk.acc_at_coverage(r, err_t, c) for k, c in POC_ACR.items()},
        }
        rows += [{"method": name, "coverage": c, "selective_error": s} for c, s in zip(cov, srisk)]
    out["risk"]["test_AURC_diff_learned_minus_confidence_CI95"] = group_boot_ci(
        test, risks["learned_risk (quality + confidence)"], risks["confidence_only (margin)"])
    out["notes"] = ("Exploratory: the D01 test split was already viewed in the PoC; nothing here was tuned on it. "
                    "Uncertainty is a placeholder (entropy of the calibrated probability) until MC dropout is added. "
                    "Versions of one eyelid are related, so CIs resample photo groups.")

    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "dec_calibration_risk.json"), "w"), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "dec_risk_coverage.csv"), index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
