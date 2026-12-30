"""M5 calibration: temperature scaling, plus ECE and Brier score.

Temperature scaling divides the model's logit by one number T, chosen on the
VALIDATION photos so that the probabilities match how often the model is right.
It never changes which side of the threshold a photo is on (the order stays the same).

v0.3 (DEC-003): inputs are validated instead of silently repaired.
  - probabilities must be finite and inside [0, 1] (no silent clipping of 1.7 or -0.2)
  - temperature must be a finite number > 0 (a negative T would flip every answer)
  - labels must be 0/1
Values exactly 0 or 1 are allowed and nudged by EPS only so the logit is finite.
"""
import numbers

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-6
T_BOUNDS = (0.05, 50.0)


class CalibrationInputError(ValueError):
    """Raised when calibration receives invalid probabilities, labels or temperature."""


def check_probabilities(p, name="p"):
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        raise CalibrationInputError(f"{name} is empty")
    if not np.all(np.isfinite(p)):
        raise CalibrationInputError(f"{name} contains NaN or infinity")
    if np.any((p < 0) | (p > 1)):
        raise CalibrationInputError(f"{name} contains values outside [0, 1]")
    return p


def check_labels(y):
    y = np.asarray(y, dtype=float)
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise CalibrationInputError("labels must be 0 or 1")
    return y


def check_temperature(T):
    if isinstance(T, (bool, np.bool_)) or not isinstance(T, numbers.Real) or not np.isfinite(float(T)):
        raise CalibrationInputError(f"temperature must be a finite number, got {T!r}")
    if T <= 0:
        raise CalibrationInputError(f"temperature must be > 0, got {T}")
    return float(T)


def to_logit(p):
    p = check_probabilities(p)
    p = np.clip(p, EPS, 1 - EPS)          # only nudges exact 0 / 1; range already validated
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def nll(p, y):
    p = np.clip(check_probabilities(p), EPS, 1 - EPS)
    y = check_labels(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(p_val, y_val):
    """Find T > 0 that minimises the log-loss on validation data."""
    z = to_logit(p_val)
    y = check_labels(y_val)
    if len(z) != len(y):
        raise CalibrationInputError("probabilities and labels have different lengths")
    res = minimize_scalar(lambda t: nll(sigmoid(z / t), y), bounds=T_BOUNDS, method="bounded")
    return check_temperature(float(res.x))


def apply_temperature(p, T):
    T = check_temperature(T)
    return sigmoid(to_logit(p) / T)


def brier(p, y):
    return float(np.mean((check_probabilities(p) - check_labels(y)) ** 2))


def ece(p, y, n_bins=10):
    """Expected calibration error for the anemia probability (equal-width bins)."""
    p = check_probabilities(p)
    y = check_labels(y)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)
