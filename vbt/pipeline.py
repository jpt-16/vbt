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
from .core.reps import Rep, RepDetector
from .core.scale import ScaleEstimator
from .core.tracker import Detection, PlateTracker


@dataclass
class FrameResult:
    t: float
    det: Detection | None
    new_reps: list[Rep] = field(default_factory=list)
    scale_ready: bool = False


class Pipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.tracker = PlateTracker(self.cfg)
        self.scale = ScaleEstimator(self.cfg.plate_mm, self.cfg.scale_window, self.cfg.min_scale_samples)
        self.reps = RepDetector(self.cfg)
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
        for (bt, bx, by) in self._backlog:                   # samples seen before scale was known
            res.new_reps += self.reps.update(bt, bx, by, mpp)
        self._backlog.clear()
        res.new_reps += self.reps.update(t, det.x, det.y, mpp)
        return res

    def finish(self) -> list[Rep]:
        mpp = self.scale.m_per_px
        return [] if mpp is None else self.reps.flush(mpp)
