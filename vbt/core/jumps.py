"""Jump detection + metrics from a tracked point (e.g. the plate of a loaded jump / jump squat).

A jump is an apex where the tracked point is in free fall: a parabola with curvature ~ -g fits the
samples around the apex. Ordinary squat tops do not satisfy that, so they are ignored.

Reported per jump
  rise_cm          apex height above the standing level (apex from the parabola fit, standing level =
                   the last still period before the countermovement). NOTE it includes the heel/toe rise at
                   takeoff (typically 3-8 cm), so it reads a little above a flight-time jump height.
  peak_vel         peak upward velocity before takeoff (m/s)
  mean_prop_vel    mean velocity from the start of the push to takeoff (acceleration > -g)  (m/s)
  depth_cm         countermovement depth: standing level - lowest point
Why not flight time? From a single tracked point the takeoff instant is ambiguous (acceleration eases into
free fall); window-based flight time overestimated height by up to ~10 cm in simulation. A foot/ground
signal is needed for that, so it is intentionally not reported here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from ..config import Config
from .signal import odd_window, resample_uniform, savgol

G = 9.81


@dataclass
class Jump:
    number: int
    t_apex: float
    rise_cm: float
    peak_vel: float
    mean_prop_vel: float
    depth_cm: float

    def as_dict(self) -> dict:
        return asdict(self)


class JumpDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.jumps: list[Jump] = []
        self.rejected: list[tuple[float, str]] = []
        self._t: list[float] = []
        self._y: list[float] = []      # y-up, px
        self._hi = 0
        self._lo = 0
        self._dir = 0                  # 0 unknown, +1 rising, -1 falling
        self._pending: list[int] = []

    def update(self, t: float, x_px: float, y_img_px: float, mpp: float) -> list[Jump]:
        i = len(self._t)
        self._t.append(t); self._y.append(-y_img_px)
        out: list[Jump] = []
        turn = self.cfg.turn_cm / 100.0 / mpp
        y = self._y
        if self._dir >= 0:                                   # rising (or unknown): track the maximum
            if y[i] > y[self._hi]:
                self._hi = i
            elif y[self._hi] - y[i] >= turn and self._dir == 1:   # dropped after a rise: that was an apex
                self._pending.append(self._hi)
                self._dir, self._lo = -1, i
            elif self._dir == 0 and y[i] - y[self._lo] >= turn:
                self._dir = 1
            if self._dir == 0 and y[i] < y[self._lo]:
                self._lo = i
        else:                                                # falling: track the minimum
            if y[i] < y[self._lo]:
                self._lo = i
            elif y[i] - y[self._lo] >= turn:
                self._dir, self._hi = 1, i
        still = []
        for a in self._pending:
            if t - self._t[a] >= self.cfg.jump_fit_s + 0.05:
                out += self._evaluate(a, mpp)
            else:
                still.append(a)
        self._pending = still
        return out

    def flush(self, mpp: float) -> list[Jump]:
        out = []
        for a in self._pending:
            out += self._evaluate(a, mpp)
        self._pending = []
        return out

    # ------------------------------------------------------------------
    def _evaluate(self, a: int, mpp: float) -> list[Jump]:
        cfg = self.cfg
        t = np.asarray(self._t); y = np.asarray(self._y) * mpp
        ta0 = t[a]
        sel = (t >= ta0 - 3.0) & (t <= ta0 + cfg.jump_fit_s + 0.2)
        if sel.sum() < 12:
            return self._rej(ta0, "too little data")
        tu, dt, yu = resample_uniform(t[sel], y[sel])
        # 1) free-fall check + sub-frame apex from a fixed-curvature (-g) parabola around the apex
        w = np.abs(tu - ta0) <= cfg.jump_fit_s
        if w.sum() < 5:
            return self._rej(ta0, "too few samples around apex")
        tau = tu[w] - ta0
        free = np.polyfit(tau, yu[w], 2)
        if abs(2 * free[0] + G) > 0.35 * G:
            return self._rej(ta0, "not free fall")
        A = np.column_stack([np.ones_like(tau), tau])
        (c, b), *_ = np.linalg.lstsq(A, yu[w] + 0.5 * G * tau ** 2, rcond=None)
        rms = float(np.sqrt(np.mean((c + b * tau - 0.5 * G * tau ** 2 - yu[w]) ** 2)))
        if rms > cfg.jump_fit_tol_cm / 100:
            return self._rej(ta0, "not free fall")
        t_apex = ta0 + b / G
        y_apex = c + b * b / (2 * G)
        # 2) smoothed kinematics before the apex
        ys, vs = savgol(yu, odd_window(cfg.jump_smooth_s, dt), 3, dt)
        acc = np.gradient(vs, dt)
        ia = int(np.argmin(np.abs(tu - ta0)))
        lo = np.searchsorted(tu, ta0 - 1.8)
        if ia - lo < 5:
            return self._rej(ta0, "too little data")
        ib = lo + int(np.argmin(ys[lo:ia]))                 # lowest point (countermovement bottom)
        # standing level = last still period before the bottom
        base = None
        n = max(int(round(0.25 / dt)), 3)
        for k in range(ib, n - 1, -1):          # still = smoothed height varies < still_cm over 0.25 s
            seg_ = ys[k - n:k]
            if np.ptp(seg_) <= cfg.still_cm / 100:
                base = float(np.median(seg_)); break
        if base is None or base < ys[ib]:
            base = float(ys[ib])        # no standing period seen (e.g. squat jump from the bottom)
        rise = y_apex - base
        if rise * 100 < cfg.min_jump_cm:
            return self._rej(ta0, "rise too small")
        ip = ib + int(np.argmax(vs[ib:ia + 1]))
        peak = float(vs[ip])
        s = ip
        while s > ib and vs[s - 1] >= cfg.conc_vel_floor: s -= 1
        e = ip
        while e < ia and acc[e] > -0.9 * G: e += 1          # push ends when acceleration reaches ~ -g
        dur = tu[e] - tu[s]
        mean_v = (ys[e] - ys[s]) / dur if dur > 0 else 0.0
        j = Jump(len(self.jumps) + 1, float(t_apex), rise * 100, peak, float(mean_v), float((base - ys[ib]) * 100))
        self.jumps.append(j)
        return [j]

    def _rej(self, t, why):
        self.rejected.append((float(t), why))
        return []
