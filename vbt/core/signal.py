"""Numpy-only Savitzky-Golay smoothing + derivative (no scipy, so it ports easily)."""
from __future__ import annotations

import numpy as np


def _coeffs(window: int, order: int):
    m = window // 2
    k = np.arange(-m, m + 1, dtype=float)
    A = np.vander(k, order + 1, increasing=True)
    pinv = np.linalg.pinv(A)
    return pinv[0], pinv[1]          # smoothing, 1st-derivative (per sample)


def odd_window(window_s: float, dt: float, order: int = 3) -> int:
    w = int(round(window_s / dt))
    w = max(w, order + 2)
    return w if w % 2 == 1 else w + 1


def savgol(y: np.ndarray, window: int, order: int, dt: float):
    """Return (smoothed, derivative) of uniformly sampled y. Edges are padded by odd reflection."""
    y = np.asarray(y, float)
    window = min(window, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if window < order + 2:
        return y.copy(), np.gradient(y, dt)
    m = window // 2
    s_c, d_c = _coeffs(window, order)
    left = 2 * y[0] - y[1:m + 1][::-1]
    right = 2 * y[-1] - y[-m - 1:-1][::-1]
    yp = np.concatenate([left, y, right])
    smooth = np.convolve(yp, s_c[::-1], mode="valid")
    deriv = np.convolve(yp, d_c[::-1], mode="valid") / dt
    return smooth, deriv


def resample_uniform(t: np.ndarray, *cols: np.ndarray):
    """Linear resample irregular samples onto a uniform grid at the median frame interval."""
    dt = float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1] + 1e-9, dt)
    return (tu, dt) + tuple(np.interp(tu, t, c) for c in cols)
