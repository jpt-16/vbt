"""Glue: frame -> tracker -> scale -> rep detector. No I/O and no UI in here.

    pipe = Pipeline(cfg)
    pipe.seed(x, y, r)                       # from tracker.acquire()
    for frame_gray, t in frames:
        result = pipe.process(frame_gray, t)  # result.new_reps is non-empty right after a rep ends
    pipe.finish()
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .core.jumps import Jump, JumpDetector
from .core.reps import Rep, RepDetector
from .core.scale import ScaleEstimator
from .core.tracker import Detection, PlateTracker


@dataclass
class FrameResult:
    t: float
    det: Detection | None
    new_reps: list[Rep] = field(default_factory=list)
    new_jumps: list[Jump] = field(default_factory=list)
    scale_ready: bool = False


class Pipeline:
    def __init__(self, cfg: Config | None = None, mode: str = "reps"):
        self.cfg = cfg or Config()
        self.mode = mode                                       # "reps" (lifts) or "jump"
        self.tracker = PlateTracker(self.cfg)
        self.scale = ScaleEstimator(self.cfg.plate_mm, self.cfg.scale_window, self.cfg.min_scale_samples)
        self.reps = RepDetector(self.cfg)
        self.jumps = JumpDetector(self.cfg)
        self.track: list[tuple[float, float, float]] = []     # (t, x, y) of every detection
        self.n_frames = 0
        self.n_lost = 0
        self._backlog: list[tuple[float, float, float]] = []

    def seed(self, x: float, y: float, r: float):
        self.tracker.seed(x, y, r)

    @property
    def m_per_px(self):
        return self.scale.m_per_px

    def process(self, gray: np.ndarray, t: float) -> FrameResult:
        self.n_frames += 1
        det = self.tracker.process(gray, t)
        res = FrameResult(t, det)
        if det is None:
            self.n_lost += 1
            return res
        self.track.append((t, det.x, det.y))
        if det.score >= self.cfg.scale_min_score and det.source != "wide":
            self.scale.add(det.r)
        mpp = self.scale.m_per_px
        res.scale_ready = mpp is not None
        if mpp is None:
            self._backlog.append((t, det.x, det.y))
            return res
        for (bt, bx, by) in self._backlog + [(t, det.x, det.y)]:   # backlog = samples before scale was known
            if self.mode == "jump":
                res.new_jumps += self.jumps.update(bt, bx, by, mpp)
            else:
                res.new_reps += self.reps.update(bt, bx, by, mpp)
        self._backlog.clear()
        return res

    def finish(self):
        """Close anything still open. Returns the final reps (or jumps in jump mode)."""
        mpp = self.scale.m_per_px
        if mpp is None:
            return []
        return self.jumps.flush(mpp) if self.mode == "jump" else self.reps.flush(mpp)
