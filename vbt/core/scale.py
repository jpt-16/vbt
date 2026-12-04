"""Pixels -> metres using a plate of known diameter as the ruler."""
from __future__ import annotations

from collections import deque

import numpy as np


class ScaleEstimator:
    """Running median of the detected plate radius. Robust to the odd bad detection."""

    def __init__(self, plate_mm: float = 450.0, window: int = 300, min_samples: int = 15):
        self.plate_m = plate_mm / 1000.0
        self.min_samples = min_samples
        self._r = deque(maxlen=window)

    def add(self, radius_px: float) -> None:
        self._r.append(float(radius_px))

    @property
    def ready(self) -> bool:
        return len(self._r) >= self.min_samples

    @property
    def radius_px(self) -> float | None:
        return float(np.median(self._r)) if self._r else None

    @property
    def m_per_px(self) -> float | None:
        r = self.radius_px
        return None if r is None or not self.ready else self.plate_m / (2.0 * r)
