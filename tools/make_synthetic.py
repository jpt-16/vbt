"""Synthetic side-view lift videos with analytic ground truth.

Used because real, reference-measured videos are not available in CI. The generator draws a 45 lb plate
(450 mm) on a barbell moving along a known trajectory, with gym clutter, a moving distractor (lifter's
head), lighting changes, sensor noise, motion blur and camera yaw. Ground truth (per-rep mean/peak
velocity, ROM) is computed from the analytic 1 kHz trajectory with the same concentric definition the
tracker uses, so it measures the vision pipeline (detection, scale, smoothing, 30 fps sampling) - NOT
agreement with a physical reference device.

    python tools/make_synthetic.py --preset squat_bright --out videos/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbt.config import Config  # noqa: E402


def minjerk(s):
    s = np.clip(s, 0, 1)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class Scenario:
    name: str = "squat_bright"
    lift: str = "squat"            # squat | bench | deadlift
    seed: int = 0
    fps: float = 30.0
    size: tuple = (960, 540)
    plate_px: float = 150.0        # plate DIAMETER in pixels (true 450 mm)
    n_reps: int = 5
    rom_m: float = 0.5
    up_s: float = 1.0              # first-rep concentric duration
    fatigue: float = 0.12          # each rep this fraction slower
    down_s: float = 1.8
    bottom_pause_s: float = 0.0
    top_pause_s: float = 0.9
    wobble_m: float = 0.006        # bar wobble amplitude
    brightness: float = 1.0
    gradient: float = 0.0          # left-right lighting gradient strength
    flicker: float = 0.0           # per-frame brightness flicker amplitude
    noise: float = 3.0             # gaussian sigma (gray levels)
    blur: float = 0.5              # shutter fraction of frame interval (motion blur)
    yaw_deg: float = 0.0           # camera not perpendicular: plate becomes an ellipse
    clutter: int = 3               # extra static circles in the background
    head_distractor: bool = True   # circle that moves with the lifter
    plate_gray: int = 35
    bg_gray: int = 150
    rack_moves: bool = True        # unrack / walkout / re-rack segments
    bg_motion: bool = False        # a person walking in the background (non-circular clutter)
    camera_roll_deg: float = 0.0
    jump_vto: float = 2.6          # lift="jump": takeoff velocity (m/s) of the first jump
    dead_stop: bool = False        # lift="jump": every jump starts from rest at the bottom (trap-bar dead-stop jump)
    toe_rise_m: float = 0.05       # lift="jump": bar height gain at takeoff (heel rise)


# ------------------------------------------------------------------ jumps
G = 9.81


def _quintic(t0, t1, p0, v0, a0, p1, v1, a1):
    T = t1 - t0

    def f(t):
        s = (np.asarray(t, float) - t0) / T
        return (p0 * (1 - 10 * s**3 + 15 * s**4 - 6 * s**5) + T * v0 * (s - 6 * s**3 + 8 * s**4 - 3 * s**5)
                + T * T * a0 * (0.5 * s**2 - 1.5 * s**3 + 1.5 * s**4 - 0.5 * s**5)
                + p1 * (10 * s**3 - 15 * s**4 + 6 * s**5) + T * v1 * (-4 * s**3 + 7 * s**4 - 3 * s**5)
                + T * T * a1 * (0.5 * s**3 - s**4 + 0.5 * s**5))
    return f


def jump_set(sc: Scenario):
    """Countermovement jumps with a physically continuous trajectory (acceleration eases to -g at
    takeoff). Returns y(t) (m, up), total duration and the list of jumps for ground truth."""
    rng = np.random.default_rng(sc.seed)
    pieces, jumps, t = [], [], 0.0
    y_to = sc.toe_rise_m
    depth = sc.rom_m
    rest = -depth if sc.dead_stop else 0.0                # level the bar rests at between jumps
    for i in range(sc.n_reps):
        vto = sc.jump_vto * (1 - 0.05 * i) * rng.uniform(0.97, 1.03)
        T = 2 * vto / G
        t_down, t_bot = t + 1.4, t + 1.4 + 0.55
        t_to = t_bot + 0.30; t_ld = t_to + T; t_ab = t_ld + 0.30; t_rec = t_ab + 0.6
        pieces += [(t, t_down, (lambda lv: lambda tt: np.full_like(tt, lv))(rest)),
                   (t_down, t_bot, _quintic(t_down, t_bot, rest, 0, 0, -depth, 0, 0)),
                   (t_bot, t_to, _quintic(t_bot, t_to, -depth, 0, 0, y_to, vto, -G)),
                   (t_to, t_ld, (lambda t0, v: lambda tt: y_to + v * (tt - t0) - 0.5 * G * (tt - t0) ** 2)(t_to, vto)),
                   (t_ld, t_ab, _quintic(t_ld, t_ab, y_to, -vto, -G, -0.25 if not sc.dead_stop else -depth - 0.05, 0, 0)),
                   (t_ab, t_rec, _quintic(t_ab, t_rec, (-0.25 if not sc.dead_stop else -depth - 0.05), 0, 0, rest, 0, 0))]
        jumps.append((t_down, t_apex := t_to + vto / G, t_to, vto))
        t = t_rec
    total = t + 1.2
    pieces.append((t, total + 1, lambda tt: np.full_like(tt, rest)))

    def y(tt):
        tt = np.asarray(tt, float); out = np.zeros_like(tt)
        for (a, b, f) in pieces:
            m = (tt >= a) & (tt < b)
            if m.any():
                out[m] = f(tt[m])
        return out + wobble(sc, tt)
    return y, total, jumps


def jump_truth(sc, y, jumps, cfg: Config | None = None):
    cfg = cfg or Config()
    rows = []
    rest = -sc.rom_m if sc.dead_stop else 0.0
    for n, (t_down, t_apex, t_to, vto) in enumerate(jumps, 1):
        tt = np.arange(t_down - 0.3, t_apex + 0.05, 0.001)
        yy = y(tt); v = np.gradient(yy, 0.001); a = np.gradient(v, 0.001)
        ib = int(np.argmin(yy)); ia = len(tt) - 1
        ip = ib + int(np.argmax(v[ib:]))
        s = ip
        while s > ib and v[s - 1] >= cfg.conc_vel_floor: s -= 1
        e = ip
        while e < ia and a[e] > -0.9 * G: e += 1
        ap = y(np.array([t_apex]))[0]
        rows.append(dict(rep=n, t_apex_s=round(t_apex, 3), rise_cm=round((ap - rest) * 100, 2),
                         flight_height_cm=round(100 * vto ** 2 / (2 * G), 2),
                         peak_vel_mps=round(v[ib:].max(), 4),
                         mean_prop_vel_mps=round((yy[e] - yy[s]) / (tt[e] - tt[s]), 4),
                         depth_cm=round((rest - yy[ib]) * 100, 2)))
    return rows


# ------------------------------------------------------------------ trajectory
def build_path(sc: Scenario):
    """Return list of segments and rep descriptors. Segment = (t0, t1, y0, y1, x0, x1, skew, kind)."""
    rng = np.random.default_rng(sc.seed)
    segs, reps = [], []
    t = 0.0

    def add(dur, y0, y1, x0=None, x1=None, skew=1.0, kind="move"):
        nonlocal t
        x0 = segs[-1][5] if x0 is None else x0
        x1 = x0 if x1 is None else x1
        segs.append((t, t + dur, y0, y1, x0, x1, skew, kind))
        t += dur

    top = 0.0
    if sc.lift == "deadlift":
        y_bottom, y_top = 0.0, sc.rom_m
        add(1.5, y_bottom, y_bottom, x0=0.0)
        for i in range(sc.n_reps):
            up = sc.up_s * (1 + sc.fatigue * i) * rng.uniform(0.95, 1.05)
            t_start = t
            add(up, y_bottom, y_top, skew=rng.uniform(0.8, 1.0), kind="up")
            reps.append((t_start, t, y_bottom, y_top))
            add(top_p := sc.top_pause_s * rng.uniform(0.6, 1.2), y_top, y_top)
            add(sc.down_s * 0.7, y_top, y_bottom)
            add(sc.bottom_pause_s + rng.uniform(0.6, 1.2), y_bottom, y_bottom)
        add(1.0, y_bottom, y_bottom)
    else:
        rack_h = 0.0
        add(1.2, rack_h, rack_h, x0=0.0)
        if sc.rack_moves:
            lift_off = 0.10 if sc.lift == "bench" else 0.07
            walk = 0.32 if sc.lift == "bench" else 0.15
            add(0.7, rack_h, rack_h + lift_off)                         # lift-off the hooks
            add(1.4, rack_h + lift_off, rack_h + lift_off, x1=walk)      # walkout / move over chest
            add(1.0, rack_h + lift_off, rack_h + lift_off)
            top = rack_h + lift_off
        for i in range(sc.n_reps):
            add(sc.down_s * rng.uniform(0.92, 1.08), top, top - sc.rom_m, skew=1.0, kind="down")
            if sc.bottom_pause_s > 0:
                add(sc.bottom_pause_s, top - sc.rom_m, top - sc.rom_m)
            up = sc.up_s * (1 + sc.fatigue * i) * rng.uniform(0.95, 1.05)
            t_start = t
            add(up, top - sc.rom_m, top, skew=rng.uniform(0.8, 1.0), kind="up")
            reps.append((t_start, t, top - sc.rom_m, top))
            add(sc.top_pause_s * rng.uniform(0.6, 1.2), top, top)
        if sc.rack_moves:
            x_now = segs[-1][5]
            add(1.2, top, top, x1=x_now - (0.32 if sc.lift == "bench" else 0.15))   # walk back
            add(0.7, top, top - (0.10 if sc.lift == "bench" else 0.07))              # re-rack
        add(1.2, segs[-1][3], segs[-1][3])
    return segs, reps, t


def path_at(segs, tt):
    """Vectorised analytic position (y up metres, x metres) at times tt."""
    tt = np.asarray(tt, float)
    y = np.zeros_like(tt); x = np.zeros_like(tt)
    for (t0, t1, y0, y1, x0, x1, skew, _) in segs:
        m = (tt >= t0) & (tt < t1)
        s = np.clip((tt[m] - t0) / (t1 - t0), 0, 1) ** skew
        k = minjerk(s)
        y[m] = y0 + (y1 - y0) * k
        x[m] = x0 + (x1 - x0) * k
    last = segs[-1]
    m = tt >= last[1]
    y[m], x[m] = last[3], last[5]
    return y, x


def wobble(sc, tt):
    """Bar wobble (hand tremor / bar whip), part of the physical bar motion and therefore of the truth."""
    r = np.random.default_rng(sc.seed + 2000)
    f, ph = r.uniform(2.0, 3.5), r.uniform(0, 6.28)
    return sc.wobble_m * np.sin(2 * np.pi * f * np.asarray(tt, float) + ph)


def ground_truth(sc, segs, reps, cfg: Config | None = None):
    """Same concentric definition as the tracker, applied to the exact 1 kHz trajectory."""
    cfg = cfg or Config()
    rows = []
    for n, (t0, t1, _, _) in enumerate(reps, 1):
        tt = np.arange(t0 - 0.2, t1 + 0.2, 0.001)
        y, _ = path_at(segs, tt)
        y = y + wobble(sc, tt)
        v = np.gradient(y, 0.001)
        ip = int(np.argmax(v))
        s = ip
        while s > 0 and v[s - 1] >= cfg.conc_vel_floor: s -= 1
        e = ip
        while e < len(v) - 1 and v[e + 1] >= cfg.conc_vel_floor: e += 1
        dur = tt[e] - tt[s]
        rows.append(dict(rep=n, t_start_s=round(tt[s], 3), t_end_s=round(tt[e], 3),
                         mean_vel_mps=round((y[e] - y[s]) / dur, 4), peak_vel_mps=round(v[ip], 4),
                         rom_cm=round((y[e] - y[s]) * 100, 2)))
    first = rows[0]["mean_vel_mps"]
    for r in rows:
        r["vel_loss_pct"] = round((1 - r["mean_vel_mps"] / first) * 100, 2)
    return rows


# ------------------------------------------------------------------ rendering
def _bg(sc, rng):
    W, H = sc.size
    g = np.linspace(0, 1, W)[None, :] * sc.gradient
    base = sc.bg_gray * (1 + g - sc.gradient / 2) * np.ones((H, 1))
    img = np.repeat(base[:, :, None], 3, 2).astype(np.float32)
    img[int(H * 0.82):] *= 0.6                                    # floor
    # texture: low-frequency blotches so the wall isn't flat
    tex = cv2.resize(rng.normal(0, 1, (H // 40 + 2, W // 40 + 2)).astype(np.float32), (W, H),
                     interpolation=cv2.INTER_CUBIC)
    img += tex[:, :, None] * 6
    img = np.clip(img, 0, 255).astype(np.uint8)
    # rack uprights (dark rectangles with hole pattern)
    for cx in (int(W * 0.18), int(W * 0.82)):
        cv2.rectangle(img, (cx - 22, 0), (cx + 22, int(H * 0.86)), (45, 45, 50), -1)
        for yy in range(10, int(H * 0.86), 26):
            cv2.circle(img, (cx, yy), 4, (120, 120, 120), -1)
    # clutter: static circles at various radii (clock, stored plates, balls, bucket tops)
    R = sc.plate_px / 2
    for i in range(sc.clutter):
        r = int(R * rng.uniform(0.35, 1.05))
        cx = int(rng.uniform(0.62, 0.95) * W) if i % 2 else int(rng.uniform(0.02, 0.1) * W)
        cy = int(rng.uniform(0.25, 0.7) * H)
        shade = int(rng.integers(30, 90))
        cv2.circle(img, (cx, cy), r, (shade,) * 3, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (200,) * 3, 2, cv2.LINE_AA)
    # a stored identical-size plate (static look-alike)
    if sc.clutter >= 2:
        cx, cy = int(W * 0.93), int(H * 0.72)
        cv2.circle(img, (cx, cy), int(R), (sc.plate_gray,) * 3, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), int(R), (110,) * 3, 4, cv2.LINE_AA)
    return img


def _draw_plate(img, cx, cy, R, sc):
    S = 4   # sub-pixel shift bits
    c = (int(round(cx * 16)), int(round(cy * 16)))
    ax = (int(round(R * np.cos(np.radians(sc.yaw_deg)) * 16)), int(round(R * 16)))
    g = sc.plate_gray
    cv2.ellipse(img, c, ax, 0, 0, 360, (g,) * 3, -1, cv2.LINE_AA, S)
    rim = (min(255, g + 28),) * 3
    th = max(2, int(R * 0.05))                      # rim drawn INSIDE radius R so the outer edge is exactly R
    axr = (ax[0] - th * 8, ax[1] - th * 8)
    cv2.ellipse(img, c, axr, 0, 0, 360, rim, th, cv2.LINE_AA, S)
    for f, col in ((0.72, g + 35), (0.5, g + 20)):
        a2 = (int(ax[0] * f), int(ax[1] * f))
        cv2.ellipse(img, c, a2, 0, 0, 360, (min(255, col),) * 3, 2, cv2.LINE_AA, S)
    hub = (int(ax[0] * 0.12), int(ax[1] * 0.12))
    cv2.ellipse(img, c, hub, 0, 0, 360, (190, 190, 195), -1, cv2.LINE_AA, S)
    # "45" text-ish marks
    cv2.putText(img, "45", (int(cx - R * 0.22), int(cy + R * 0.62)), cv2.FONT_HERSHEY_SIMPLEX,
                R / 60, (min(255, g + 110),) * 3, 2, cv2.LINE_AA)


def render_frame(sc, bg, cx, cy, head_cy, R, person_x=None):
    img = bg.copy()
    W, H = sc.size
    if sc.lift != "bench":
        # lifter: torso behind the bar + head that moves with the bar (round distractor)
        tx = int(cx - R * 1.3)
        cv2.ellipse(img, (tx, int(head_cy + R * 1.9)), (int(R * 0.55), int(R * 1.5)), 0, 0, 360, (60, 40, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (tx, int(head_cy)), int(R * 0.34), (120, 150, 190), -1, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (int(W * 0.55), int(H * 0.72)), (int(R * 3.2), int(R * 0.45)), 0, 0, 360, (60, 40, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (int(W * 0.55 - R * 3.3), int(H * 0.70)), int(R * 0.34), (120, 150, 190), -1, cv2.LINE_AA)
    if person_x is not None:
        cv2.rectangle(img, (int(person_x), int(H * 0.35)), (int(person_x + R * 0.8), int(H * 0.9)), (70, 60, 90), -1)
        cv2.circle(img, (int(person_x + R * 0.4), int(H * 0.30)), int(R * 0.3), (120, 150, 190), -1, cv2.LINE_AA)
    # bar + sleeve behind plate
    cv2.line(img, (int(cx - R * 2.6), int(cy)), (int(cx + R * 0.1), int(cy)), (175, 175, 180), max(3, int(R * 0.07)), cv2.LINE_AA)
    _draw_plate(img, cx, cy, R, sc)
    return img


def render(sc: Scenario, out_dir: str):
    rng = np.random.default_rng(sc.seed + 1000)
    if sc.lift == "jump":
        yfun, total, jumps = jump_set(sc)
        segs = [(0, total + 1, 0, 0, 0, 0, 1.0, "move")]
        gt = jump_truth(sc, yfun, jumps)
        path_at = lambda segs_, tt: (yfun(tt), np.zeros_like(np.asarray(tt, float)))   # noqa: E731
    else:
        segs, reps, total = build_path(sc)
        gt = ground_truth(sc, segs, reps)
        path_at = globals()["path_at"]
    W, H = sc.size
    mpp = 0.45 / sc.plate_px
    R = sc.plate_px / 2
    bg = _bg(sc, rng)
    n_frames = int(total * sc.fps)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{sc.name}.mp4")
    truth_path = []                                  # per-frame true plate centre (for tracker debugging)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), sc.fps, (W, H))
    # place the path so the plate stays in frame: lowest point 30 px above the vertical centre-bottom
    ys, xs = path_at(segs, np.linspace(0, total, 400))
    span = (ys.max() - ys.min()) / mpp
    y0_px = (H + span) / 2 - 30                          # image y of the path's lowest point
    low = ys.min()
    x_base = W * 0.40
    n_sub = 3 if sc.blur > 0 else 1
    for f in range(n_frames):
        acc = None
        for k in range(n_sub):
            tt = (f + (k / max(n_sub - 1, 1) - 0.5) * sc.blur if n_sub > 1 else f) / sc.fps
            y, x = path_at(segs, np.array([max(tt, 0)]))
            y = y[0] + (0.0 if sc.lift == "jump" else wobble(sc, tt))
            cy = y0_px - (y - low) / mpp
            cx = x_base + x[0] / mpp
            px = None
            if sc.bg_motion:
                px = W * 0.97 - ((f / sc.fps) * 55) % (W * 1.05)
            img = render_frame(sc, bg, cx, cy, cy - R * 2.3 + (y - 0) * 0, R, px)
            acc = img.astype(np.float32) if acc is None else acc + img
        tt0 = f / sc.fps
        y0_, x0_ = path_at(segs, np.array([tt0]))
        y0_ = y0_[0] + (0.0 if sc.lift == "jump" else wobble(sc, tt0))
        truth_path.append((tt0, x_base + x0_[0] / mpp, y0_px - (y0_ - low) / mpp))
        img = acc / n_sub
        img *= sc.brightness * (1 + sc.flicker * np.sin(2 * np.pi * 0.37 * f + 1.3 * f * f % 6.28))
        if sc.noise > 0:
            img += rng.normal(0, sc.noise, img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if sc.camera_roll_deg:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), sc.camera_roll_deg, 1.0)
            img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        vw.write(img)
    vw.release()
    with open(os.path.join(out_dir, f"{sc.name}_truth.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gt[0].keys()))
        w.writeheader(); w.writerows(gt)
    np.savetxt(os.path.join(out_dir, f"{sc.name}_path.csv"), np.array(truth_path), delimiter=",",
               header="t,cx_px,cy_px", comments="", fmt="%.4f")
    with open(os.path.join(out_dir, f"{sc.name}_scenario.json"), "w") as fh:
        json.dump(asdict(sc), fh, indent=1)
    return path


PRESETS = {
    # A: easy reference: bright gym, perpendicular camera, squat
    "squat_bright": Scenario(name="squat_bright", lift="squat", seed=1, n_reps=5, rom_m=0.50, up_s=0.95),
    # B: dim light, noisy, 25 deg yaw (elliptical plate), paused bench with wobble
    "bench_dim_yaw": Scenario(name="bench_dim_yaw", lift="bench", seed=2, n_reps=4, rom_m=0.38, up_s=1.3,
                              down_s=2.0, bottom_pause_s=1.0, wobble_m=0.010, brightness=0.55, noise=7.0,
                              yaw_deg=25.0, bg_gray=110, plate_px=140.0),
    # C: 60 fps deadlift, strong gradient + flicker, heavy clutter, background walker
    "deadlift_clutter_60fps": Scenario(name="deadlift_clutter_60fps", lift="deadlift", seed=3, fps=60.0,
                                       n_reps=6, rom_m=0.62, up_s=1.4, fatigue=0.18, gradient=0.8,
                                       flicker=0.06, clutter=6, bg_motion=True, plate_px=165.0),
    # D: hard: low res, small plate, strong blur, low contrast plate, camera roll
    # jump set: loaded jumps with a bar on the back, 60 fps
    "jump_cmj_60fps": Scenario(name="jump_cmj_60fps", lift="jump", seed=5, fps=60.0, n_reps=3, rom_m=0.30,
                               jump_vto=2.6, wobble_m=0.002, plate_px=150.0),
    # trap-bar dead-stop jumps: shallow pull from rest, bar sways in the hands
    "jump_trap_deadstop_60fps": Scenario(name="jump_trap_deadstop_60fps", lift="jump", seed=6, fps=60.0, n_reps=3,
                                         rom_m=0.22, jump_vto=2.2, wobble_m=0.010, dead_stop=True, plate_px=150.0),
    "squat_hard_lowres": Scenario(name="squat_hard_lowres", lift="squat", seed=4, size=(640, 480),
                                  plate_px=80.0, n_reps=5, rom_m=0.45, up_s=0.8, blur=1.0, noise=6.0,
                                  plate_gray=80, bg_gray=120, camera_roll_deg=3.0, brightness=0.8),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS) + ["all"], default="all")
    ap.add_argument("--out", default="videos")
    a = ap.parse_args()
    for name in (PRESETS if a.preset == "all" else [a.preset]):
        print("rendered", render(PRESETS[name], a.out))
