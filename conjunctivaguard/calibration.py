"""M5 calibration: temperature scaling, plus ECE and Brier score.

Temperature scaling divides the model's logit by one number T, chosen on the
VALIDATION photos so that the probabilities match how often the model is right.
It never changes which side of the threshold a photo is on (the order stays the same).
"""
import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-6


def to_logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def nll(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(p_val, y_val):
    """Find T > 0 that minimises the log-loss on validation data."""
    z = to_logit(p_val)
    res = minimize_scalar(lambda t: nll(sigmoid(z / t), y_val), bounds=(0.05, 50.0), method="bounded")
    return float(res.x)


def apply_temperature(p, T):
    return sigmoid(to_logit(p) / T)


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(p, y, n_bins=10):
    """Expected calibration error for the anemia probability (equal-width bins)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)
