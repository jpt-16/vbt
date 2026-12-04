"""Online rep segmentation + per-rep metrics.

Feed it (t, x_px, y_px) for every frame where the bar was found. It watches vertical position with a
hysteresis ("zig-zag") filter, so wobble smaller than `turn_cm` never creates a turn. Each
bottom -> top rise is a candidate concentric phase; candidates are accepted or rejected against the
thresholds in Config. Accepted reps are returned as soon as the top has been confirmed.

Position is handled in pixels (image y grows downward; we flip it so "up" is positive) and only
converted to metres through the current m/px scale when a rep is evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from ..config import Config
from .signal import odd_window, resample_uniform, savgol


@dataclass
class Rep:
    number: int
    t_start: float
    t_end: float
    mean_vel: float        # m/s over the concentric phase
    peak_vel: float        # m/s
    rom_cm: float
    vel_loss_pct: float    # vs. first accepted rep (0 for rep 1)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rejected:
    t_start: float
    t_end: float
    reason: str
    rom_cm: float
    duration_s: float
    peak_vel: float


class RepDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reps: list[Rep] = []
        self.rejected: list[Rejected] = []
        self._t: list[float] = []
        self._x: list[float] = []
        self._y: list[float] = []     # y-up, pixels
        self._off = 0                 # absolute index of _t[0]
        self._dir = 0                 # 0 unknown, +1 rising, -1 falling
        self._lo = 0                  # absolute index of running min
        self._hi = 0                  # absolute index of running max
        self._valley: int | None = None
        self._first_mean: float | None = None

    # ------------------------------------------------------------------ public
    def update(self, t: float, x_px: float, y_img_px: float, m_per_px: float) -> list[Rep]:
        """Add one sample. Returns reps that completed with this sample (usually none)."""
        i = self._off + len(self._t)
        self._t.append(t); self._x.append(x_px); self._y.append(-y_img_px)
        if i == 0:
            self._lo = self._hi = 0
            return []
        turn = self.cfg.turn_cm / 100.0 / m_per_px
        y = self._yv
        out: list[Rep] = []

        if self._dir == 0:
            if y(i) < y(self._lo): self._lo = i
            if y(i) > y(self._hi): self._hi = i
            if y(i) - y(self._lo) >= turn:
                self._valley, self._dir, self._hi = self._lo, +1, i
            elif y(self._hi) - y(i) >= turn:
                self._dir, self._lo = -1, i
        elif self._dir == +1:
            if y(i) > y(self._hi):
                self._hi = i
            elif (y(self._hi) - y(i) >= turn or
                  self._tv(i) - self._tv(self._hi) >= self.cfg.settle_s):
                out += self._finish_rise(self._valley, self._hi, m_per_px)
                self._dir, self._lo = -1, i
        else:
            if y(i) < y(self._lo):
                self._lo = i
            elif y(i) - y(self._lo) >= turn:
                self._valley, self._dir, self._hi = self._lo, +1, i
        self._trim()
        return out

    def flush(self, m_per_px: float) -> list[Rep]:
        """End of video: a rise still in progress is closed at its highest point."""
        out: list[Rep] = []
        if self._dir == +1 and self._valley is not None:
            out += self._finish_rise(self._valley, self._hi, m_per_px)
            self._dir = 0
        return out

    # ----------------------------------------------------------------- helpers
    def _yv(self, i): return self._y[i - self._off]
    def _tv(self, i): return self._t[i - self._off]

    def _trim(self):
        keep_from = min(self._valley if self._valley is not None else self._lo, self._lo) - 200
        drop = keep_from - self._off
        if drop > 4000:                       # amortised: only trim occasionally
            del self._t[:drop], self._x[:drop], self._y[:drop]
            self._off += drop

    def _finish_rise(self, vi: int, pi: int, mpp: float) -> list[Rep]:
        cfg = self.cfg
        a = max(vi - self._off, 0); b = pi - self._off
        t = np.asarray(self._t); x = np.asarray(self._x); y = np.asarray(self._y)
        t0, t1 = t[a], t[b]
        if b - a < 3:
            return self._reject(t0, t1, "too few samples", 0, t1 - t0, 0)
        max_gap = float(np.max(np.diff(t[a:b + 1])))
        # context either side so the smoother has no edge effects inside the rep
        pad = max(1, int(round(cfg.smooth_window_s * 1.5 / max(np.median(np.diff(t[a:b + 1])), 1e-3))))
        lo, hi = max(a - pad, 0), min(b + pad + 1, len(t))
        tu, dt, yu, xu = resample_uniform(t[lo:hi], y[lo:hi], x[lo:hi])
        w = odd_window(cfg.smooth_window_s, dt)
        ys, vs = savgol(yu, w, 3, dt)
        xs, _ = savgol(xu, w, 3, dt)
        ys *= mpp; vs *= mpp; xs *= mpp
        i0, i1 = np.searchsorted(tu, t0), np.searchsorted(tu, t1)
        i1 = min(i1, len(tu) - 1)
        seg = vs[i0:i1 + 1]
        if len(seg) < 3:
            return self._reject(t0, t1, "too few samples", 0, t1 - t0, 0)
        ip = int(np.argmax(seg)) + i0
        peak = float(vs[ip])
        # concentric = contiguous run around peak velocity where v stays above the floor
        s = ip
        while s > i0 and vs[s - 1] >= cfg.conc_vel_floor: s -= 1
        e = ip
        while e < i1 and vs[e + 1] >= cfg.conc_vel_floor: e += 1
        dur = float(tu[e] - tu[s])
        rom_m = float(ys[e] - ys[s])
        mean = rom_m / dur if dur > 0 else 0.0
        horiz = abs(float(xs[e] - xs[s]))
        ts, te = float(tu[s]), float(tu[e])

        if max_gap > cfg.max_gap_s:                     reason = "tracking gap"
        elif rom_m * 100 < cfg.min_rom_cm:              reason = "ROM too small"
        elif dur < cfg.min_conc_s:                      reason = "too short"
        elif dur > cfg.max_conc_s:                      reason = "too long"
        elif peak < cfg.min_peak_vel:                   reason = "too slow"
        elif horiz > cfg.max_horiz_ratio * rom_m:       reason = "mostly horizontal"
        else:                                           reason = ""
        if reason:
            return self._reject(ts, te, reason, rom_m * 100, dur, peak)

        if self._first_mean is None:
            self._first_mean = mean
        loss = (1.0 - mean / self._first_mean) * 100.0
        rep = Rep(len(self.reps) + 1, ts, te, mean, peak, rom_m * 100, loss)
        self.reps.append(rep)
        return [rep]

    def _reject(self, t0, t1, reason, rom_cm, dur, peak) -> list[Rep]:
        self.rejected.append(Rejected(float(t0), float(t1), reason, float(rom_cm), float(dur), float(peak)))
        return []
