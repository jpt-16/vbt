from __future__ import annotations

import time

import cv2
import numpy as np


class FrameSource:
    """Video file or live webcam. Yields (frame_bgr, t_seconds)."""

    def __init__(self, source: str):
        self.live = source.isdigit()
        self.cap = cv2.VideoCapture(int(source) if self.live else source)
        if not self.cap.isOpened():
            raise IOError(f"cannot open video source: {source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.live else 0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def __iter__(self):
        i, t0 = 0, time.monotonic()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            yield frame, (time.monotonic() - t0) if self.live else i / self.fps
            i += 1

    def sample_gray(self, n: int = 40):
        """n evenly spaced gray frames across a file (for plate acquisition), then rewind."""
        idx = np.linspace(0, max(self.n_frames - 1, 0), min(n, max(self.n_frames, 1))).astype(int)
        out = []
        for k in idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, f = self.cap.read()
            if ok:
                out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return out

    def release(self):
        self.cap.release()


class VideoSink:
    """Annotated-video writer. The ONLY video file the program writes."""

    def __init__(self, path: str, fps: float, size):
        self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.w.isOpened():
            raise IOError(f"cannot write video: {path}")

    def write(self, frame):
        self.w.write(frame)

    def release(self):
        self.w.release()
