"""Find and follow the barbell plate (a 450 mm circle seen side-on).

Per frame (tracking mode) the cost is one small Hough-circle search around the predicted position
plus a radial-edge refinement. Everything is plain OpenCV/numpy, so it ports to a Jetson / Pi
(or re-implement `find_circles` with another detector - nothing else depends on Hough).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import Config


@dataclass
class Detection:
    t: float
    x: float            # centre, px
    y: float
    r: float            # plate radius in px (vertical semi-axis, so camera yaw does not bias it)
    score: float        # 0..1, fraction of the rim that agrees with the fitted circle
    source: str         # "hough" | "refine" | "wide"


# --------------------------------------------------------------------------- low level
def _stretch(gray: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(gray[::4, ::4], (1, 99))
    if hi - lo < 20:
        hi = lo + 20
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def find_circles(gray: np.ndarray, rmin: float, rmax: float, max_n: int = 8):
    """Hough circle candidates [(x, y, r), ...] in gray's pixel units."""
    g = cv2.GaussianBlur(_stretch(gray), (5, 5), 1.5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, 1.5, max(rmin, 8), param1=140, param2=0.75,
                         minRadius=int(max(rmin, 5)), maxRadius=int(rmax))
    return [] if c is None else [tuple(map(float, v[:3])) for v in c[0][:max_n]]


def refine_circle(gray: np.ndarray, cx: float, cy: float, r: float, n_ang: int = 72,
                  lo: float = 0.8, hi: float = 1.2, min_contrast: float = 10.0):
    """Fit the rim around a rough circle. Returns (x, y, r_vertical, score) or None.

    Casts n_ang rays, takes the strongest radial intensity step on each, then robustly fits an
    axis-aligned ellipse (camera yaw squashes the plate horizontally only). Score = inlier fraction.
    """
    rs = np.arange(r * lo, r * hi + 1.0, 1.0, dtype=np.float32)
    if len(rs) < 8:
        return None
    th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False, dtype=np.float32)
    mx = (cx + np.outer(np.cos(th), rs)).astype(np.float32)
    my = (cy + np.outer(np.sin(th), rs)).astype(np.float32)
    prof = cv2.remap(gray.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    inside = (prof >= 0).all(axis=1)
    d = np.abs(prof[:, 4:] - prof[:, :-4])                    # 4 px baseline step size
    mx_ = d.max(axis=1)
    # The plate's silhouette is its OUTERMOST strong edge (inner rims/rings can be stronger): take the
    # outermost local maximum that reaches half of the strongest step on that ray.
    pad = np.pad(d, ((0, 0), (1, 1)), constant_values=-1)
    is_pk = (d >= pad[:, :-2]) & (d >= pad[:, 2:]) & (d >= np.maximum(0.5 * mx_, min_contrast)[:, None])
    k = d.shape[1] - 1 - np.argmax(is_pk[:, ::-1], axis=1)
    k = np.where(is_pk.any(axis=1), k, np.argmax(d, axis=1))
    strength = d[np.arange(n_ang), k]
    kk = np.clip(k, 1, d.shape[1] - 2)
    a, b, c = d[np.arange(n_ang), kk - 1], d[np.arange(n_ang), kk], d[np.arange(n_ang), kk + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0)
    rad = rs[kk] + 2.0 + off                                  # +2: centre of the 4 px baseline
    good = inside & (strength >= min_contrast)
    if good.sum() < n_ang * 0.35:
        return None
    px = cx + rad * np.cos(th); py = cy + rad * np.sin(th)
    keep = good.copy()
    model = None
    for _ in range(3):
        if keep.sum() < 12:
            return None
        model = _fit_ellipse(px[keep], py[keep], cx, cy, r)
        if model is None:
            return None
        ex, ey, ea, eb = model
        relx, rely = px - ex, py - ey
        q = np.sqrt((relx / ea) ** 2 + (rely / eb) ** 2) + 1e-9
        dist = np.abs(np.hypot(relx, rely) * (1 - 1 / q))
        keep = good & (dist < max(1.5, 0.02 * r))
    score = float(keep.sum()) / n_ang
    ex, ey, ea, eb = model
    return ex, ey, eb, score


def _fit_ellipse(x, y, cx0, cy0, r0):
    """Axis-aligned ellipse by linear LS; falls back to a circle if the ellipse is implausible."""
    u = (x - cx0) / r0; v = (y - cy0) / r0
    # circle (Kasa)
    A = np.column_stack([u, v, np.ones_like(u)])
    sol, *_ = np.linalg.lstsq(A, -(u * u + v * v), rcond=None)
    ccx, ccy = -sol[0] / 2, -sol[1] / 2
    rr2 = ccx * ccx + ccy * ccy - sol[2]
    if rr2 <= 0:
        return None
    rc = np.sqrt(rr2)
    circle = (cx0 + ccx * r0, cy0 + ccy * r0, rc * r0, rc * r0)
    # ellipse a x^2 + b y^2 + c x + d y = 1
    E = np.column_stack([u * u, v * v, u, v])
    s2, *_ = np.linalg.lstsq(E, np.ones_like(u), rcond=None)
    a, b, c, d = s2
    if a <= 0 or b <= 0:
        return circle
    ex, ey = -c / (2 * a), -d / (2 * b)
    K = 1 + a * ex * ex + b * ey * ey
    ea, eb = np.sqrt(K / a), np.sqrt(K / b)
    if not (0.7 <= ea / eb <= 1.1):
        return circle
    return cx0 + ex * r0, cy0 + ey * r0, ea * r0, eb * r0


def grow_circle(gray: np.ndarray, x: float, y: float, r: float, min_score: float = 0.4):
    """Hough often locks onto an inner ring/hub. Look for a larger concentric rim with strong support
    and return the outermost one that qualifies (falls back to the plain refinement)."""
    base = refine_circle(gray, x, y, r)
    for k in (2.2, 1.9, 1.65, 1.45, 1.3, 1.15):
        ref = refine_circle(gray, x, y, r * k, lo=0.92, hi=1.08)
        if ref is not None and ref[3] >= min_score:
            return refine_circle(gray, ref[0], ref[1], ref[2]) or ref
    return base


# --------------------------------------------------------------------------- acquisition
def _rim_motion(diff_img: np.ndarray, x: float, y: float, r: float, n: int = 48) -> float:
    """Mean |frame - background| along a circle's rim, relative to the frame's median difference."""
    h, w = diff_img.shape
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = np.clip((x + r * np.cos(th)).astype(int), 0, w - 1)
    ys = np.clip((y + r * np.sin(th)).astype(int), 0, h - 1)
    return float(diff_img[ys, xs].mean() / (np.median(diff_img) + 1.0))


def acquire(grays: list[np.ndarray], min_score: float = 0.45, work_width: int = 640,
            min_motion: float = 3.0):
    """Pick the barbell plate out of sampled frames spread over the whole clip.

    Static look-alikes (clock, stored plates, rack holes) look like the temporal-median background in
    every frame, so the pixels along their rim show no difference from it. The plate moves, so where it
    is in a given frame it differs strongly from the background there. Among moving round things the one with the most consistent size and best rim support wins.
    Returns (x, y, r, frame_idx) in full-resolution pixels, or None.
    """
    H, W = grays[0].shape
    f = min(1.0, work_width / W)
    smalls = [cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else g for g in grays]
    # normalise global brightness per frame so lighting flicker is not mistaken for motion
    stack = np.stack([s.astype(np.float32) / (s.mean() + 1e-3) for s in smalls]) * 128.0
    background = np.median(stack, axis=0)            # what the scene looks like when nothing moves
    diffs = [cv2.GaussianBlur(np.abs(fr - background), (5, 5), 1.5) for fr in stack]
    cands = []                                              # (frame, x, y, r, score, motion)
    for fi, (g, small) in enumerate(zip(grays, smalls)):
        for (x, y, r) in find_circles(small, 0.02 * small.shape[1], 0.22 * small.shape[1], 12):
            x, y, r = x / f, y / f, r / f
            ref = grow_circle(cv2.GaussianBlur(g, (3, 3), 1.0), x, y, r, min_score)
            if ref and ref[3] >= min_score:
                mot = _rim_motion(diffs[fi], ref[0] * f, ref[1] * f, ref[2] * f)
                cands.append((fi, ref[0], ref[1], ref[2], ref[3], mot))
    if not cands:
        return None
    arr = np.array(cands)
    mov = arr[arr[:, 5] >= min_motion]
    if len(mov) == 0:
        mov = arr                                           # nothing moved enough: best effort
    mov = mov[np.argsort(mov[:, 3])]
    clusters, cur = [], [0]
    for i in range(1, len(mov)):
        if mov[i, 3] <= mov[cur[-1], 3] * 1.12:
            cur.append(i)
        else:
            clusters.append(cur); cur = [i]
    clusters.append(cur)
    best, best_val = None, -1.0
    for cl in clusters:
        m = mov[cl]
        frames = np.unique(m[:, 0])
        ys = m[:, 2]
        rng = np.percentile(ys, 90) - np.percentile(ys, 10) if len(ys) > 2 else 0.0
        r_med = np.median(m[:, 3])
        total = sum(m[m[:, 0] == fr, 4].max() for fr in frames)
        # prior: the 450 mm plate is the biggest moving round object near the bar (bigger than a head)
        val = total * (1.0 if rng >= 0.5 * r_med else 0.3) * r_med ** 2
        if val > best_val:
            best, best_val = m, val
    first = best[np.argmax(best[:, 5] * best[:, 4])]       # the member that moves most clearly
    return float(first[1]), float(first[2]), float(np.median(best[:, 3])), int(first[0])


# --------------------------------------------------------------------------- tracking
class PlateTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.r_est: float | None = None
        self.pos: tuple[float, float] | None = None
        self.vel = (0.0, 0.0)             # px per frame
        self._last_t: float | None = None
        self.misses = 0

    def seed(self, x: float, y: float, r: float):
        self.pos, self.r_est, self.vel, self.misses = (x, y), r, (0.0, 0.0), 0
        self._wide_first = True

    # -- API ----------------------------------------------------------------------
    def process(self, gray: np.ndarray, t: float) -> Detection | None:
        if self.pos is None:
            return None
        det = None
        if self.misses < self.cfg.reacquire_after and not getattr(self, "_wide_first", False):
            det = self._track(gray, t)
        else:
            det = self._wide(gray, t)
            self._wide_first = False
        if det is None:
            self.misses += 1
            return None
        dt = 1.0 if self._last_t is None else max(t - self._last_t, 1e-3)
        if self.misses == 0 and self._last_t is not None:
            nvx, nvy = (det.x - self.pos[0]), (det.y - self.pos[1])
            self.vel = (0.6 * self.vel[0] + 0.4 * nvx, 0.6 * self.vel[1] + 0.4 * nvy)
        else:
            self.vel = (0.0, 0.0)
        self.misses = 0
        self.pos = (det.x, det.y)
        self._last_t = t
        if det.score >= 0.5:
            self.r_est = 0.9 * self.r_est + 0.1 * det.r
        return det

    # -- internals ----------------------------------------------------------------
    def _track(self, gray, t):
        r = self.r_est
        px, py = self.pos[0] + self.vel[0], self.pos[1] + self.vel[1]
        half = int(r * 1.7 + 3 * np.hypot(*self.vel) + 12)
        H, W = gray.shape
        x0, y0 = max(int(px) - half, 0), max(int(py) - half, 0)
        x1, y1 = min(int(px) + half, W), min(int(py) + half, H)
        if x1 - x0 < 2 * r * 0.9 or y1 - y0 < 2 * r * 0.9:
            return None
        roi = gray[y0:y1, x0:x1]
        blur = cv2.GaussianBlur(roi, (3, 3), 1.0)
        best, best_val = None, -1.0
        tried = [(px - x0, py - y0, r, "refine")]
        for (x, y, rr) in find_circles(roi, r * (1 - self.cfg.radius_tol), r * (1 + self.cfg.radius_tol), 4):
            tried.append((x, y, rr, "hough"))
        for (x, y, rr, src) in tried:
            ref = refine_circle(blur, x, y, rr)
            if ref is None or ref[3] < self.cfg.track_min_score:
                continue
            if abs(ref[2] - r) > self.cfg.radius_tol * r:
                continue
            dist = np.hypot(ref[0] + x0 - px, ref[1] + y0 - py) / r
            if dist > 1.2:
                continue
            val = ref[3] - 0.25 * dist + (0.05 if src == "hough" else 0)
            if val > best_val:
                best, best_val = (ref[0] + x0, ref[1] + y0, ref[2], ref[3], src), val
        if best is None:
            return None
        return Detection(t, *best)

    def _wide(self, gray, t):
        """Whole-frame search for a circle of about the right size, nearest the last known position."""
        H, W = gray.shape
        f = min(1.0, 640 / W)
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
        r = self.r_est
        blur = cv2.GaussianBlur(gray, (3, 3), 1.0)
        best, best_val = None, -1.0
        for (x, y, rr) in find_circles(small, r * f * (1 - self.cfg.radius_tol), r * f * (1 + self.cfg.radius_tol), 10):
            ref = refine_circle(blur, x / f, y / f, rr / f)
            if ref is None or ref[3] < self.cfg.track_min_score or abs(ref[2] - r) > self.cfg.radius_tol * r:
                continue
            # a bar travels vertically, so horizontal offset is penalised much more than vertical
            dist = abs(ref[0] - self.pos[0]) / (4 * r) + 0.5 * abs(ref[1] - self.pos[1]) / H
            val = ref[3] - dist
            if val > best_val:
                best, best_val = (ref[0], ref[1], ref[2], ref[3], "wide"), val
        return None if best is None else Detection(t, *best)
