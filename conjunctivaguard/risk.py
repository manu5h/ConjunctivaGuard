"""M6 learned risk estimator (first version).

Goal: estimate r = P(the screening answer is wrong | what we can see at prediction time).
Inputs are ONLY prediction-time information: quality profile, calibrated probability
and an uncertainty value. The true label is used OFFLINE to build the training target
(was the answer wrong?), never as an input.

Training uses group-separated folds, so photos of the same eyelid never sit on
both sides of a fold.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from .calibration import to_logit

FEATURES = ["glare_share", "brightness", "sharpness", "sharp_missing",
            "p_cal", "uncertainty", "margin"]
QUALITY_ONLY = ["glare_share", "brightness", "sharpness", "sharp_missing"]


def entropy(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def build_features(df, p_cal, thr_cal, sharp_fill):
    """Feature table. sharp_fill = value used for missing sharpness (median from validation)."""
    X = df[["glare_share", "brightness", "sharpness"]].astype(float).copy()
    X["sharp_missing"] = (~np.isfinite(X["sharpness"])).astype(float)
    X["sharpness"] = X["sharpness"].where(np.isfinite(X["sharpness"]), sharp_fill)
    X["p_cal"] = p_cal
    X["uncertainty"] = entropy(p_cal)                  # placeholder until MC dropout is added
    X["margin"] = np.abs(to_logit(p_cal) - to_logit(thr_cal))  # distance from the decision threshold
    return X


def error_target(p, y, thr):
    """1 when the yes/no screening answer is wrong (built offline from labels)."""
    return ((np.asarray(p) >= thr).astype(int) != np.asarray(y).astype(int)).astype(int)


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def oof_risk(X, err, groups, cols, n_splits=5):
    """Out-of-fold risk on the development set, with group-separated folds."""
    r = np.full(len(X), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, err, groups):
        assert set(np.asarray(groups)[tr]).isdisjoint(np.asarray(groups)[te])
        m = make_model().fit(X.iloc[tr][cols], err[tr])
        r[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
    return r


def risk_coverage(risk, err):
    """Accept the lowest-risk photos first. Returns coverage, risk (error rate) and AURC."""
    order = np.argsort(risk, kind="stable")
    e = np.asarray(err, float)[order]
    n = np.arange(1, len(e) + 1)
    sel_risk = np.cumsum(e) / n
    return n / len(e), sel_risk, float(sel_risk.mean())


def acc_at_coverage(risk, err, cov):
    order = np.argsort(risk, kind="stable")
    k = max(1, int(round(cov * len(order))))
    return float(1 - np.asarray(err, float)[order[:k]].mean())


def auroc(err, risk):
    return float(roc_auc_score(err, risk))
