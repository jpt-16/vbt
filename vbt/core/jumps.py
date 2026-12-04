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
    vel_height_cm: float = 0.0  # peak_vel^2 / 2g: takeoff-velocity height; runs ~3-6 cm above true flight height
    from_rest: bool = False   # no standing period / dip found: rise is measured from where the bar started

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
        A = np.column_stack([np.ones_like(tau), tau])
        (c, b), *_ = np.linalg.lstsq(A, yu[w] + 0.5 * G * tau ** 2, rcond=None)
        rms = float(np.sqrt(np.mean((c + b * tau - 0.5 * G * tau ** 2 - yu[w]) ** 2)))
        free_fall = abs(2 * free[0] + G) <= cfg.jump_curv_tol * G and rms <= cfg.jump_fit_tol_cm / 100
        if not free_fall and cfg.jump_alt_peak_vel <= 0:
            return self._rej(ta0, "not free fall")
        if free_fall:
            t_apex, y_apex = ta0 + b / G, c + b * b / (2 * G)
        else:                                    # swaying bar: take the highest sample, decide on peak velocity below
            k = int(np.argmax(yu[w])); t_apex, y_apex = tu[w][k], yu[w][k]
        # 2) smoothed kinematics before the apex
        ys, vs = savgol(yu, odd_window(cfg.jump_smooth_s, dt), 3, dt)
        acc = np.gradient(vs, dt)
        ia = int(np.argmin(np.abs(tu - ta0)))
        lo = np.searchsorted(tu, ta0 - 1.8)
        if ia - lo < 5:
            return self._rej(ta0, "too little data")
        ib = lo + int(np.argmin(ys[lo:ia]))                 # lowest point (countermovement bottom)
        # standing level = last still period before the bottom. Judged on a heavily smoothed copy (a hanging
        # bar sways at 2-4 Hz) and taken as the median height, so sway does not hide or bias it.
        slow = savgol(yu, odd_window(0.5, dt), 2, dt)[0]
        base = None
        n = max(int(round(0.3 / dt)), 3)
        for k in range(ib, n - 1, -1):          # still = slow height varies < still_cm over 0.3 s
            if np.ptp(slow[k - n:k]) <= cfg.still_cm / 100:
                base = float(np.median(yu[k - n:k])); break
        from_rest = base is None or base - ys[ib] < 0.02     # started at rest at the bottom (dead-stop / squat jump)
        if base is None or base < ys[ib]:
            base = float(ys[ib])
        rise = y_apex - base
        if rise * 100 < cfg.min_jump_cm:
            return self._rej(ta0, "rise too small")
        ip = ib + int(np.argmax(vs[ib:ia + 1]))
        peak = float(vs[ip])
        # physical consistency: to rise that far above the start (minus up to ~10 cm of heel rise) the bar needs
        # roughly sqrt(2 g h) of upward speed; slow recovery tops after a landing do not have it
        need = 0.7 * float(np.sqrt(2 * G * max(rise - 0.10, 0.02)))
        if peak < need:
            return self._rej(ta0, "too slow for that rise")
        if not free_fall and peak < cfg.jump_alt_peak_vel:
            return self._rej(ta0, "not free fall")
        s = ip
        while s > ib and vs[s - 1] >= cfg.conc_vel_floor: s -= 1
        e = ip
        while e < ia and acc[e] > -0.9 * G: e += 1          # push ends when acceleration reaches ~ -g
        dur = tu[e] - tu[s]
        mean_v = (ys[e] - ys[s]) / dur if dur > 0 else 0.0
        j = Jump(len(self.jumps) + 1, float(t_apex), rise * 100, peak, float(mean_v), float((base - ys[ib]) * 100),
                 100 * peak * peak / (2 * G), from_rest)
        self.jumps.append(j)
        return [j]

    def _rej(self, t, why):
        self.rejected.append((float(t), why))
        return []
