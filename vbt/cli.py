"""Command line: python -m vbt VIDEO_OR_CAMERA_INDEX [options]"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from collections import deque

import cv2

from .config import Config, apply_bar_preset
from .core.tracker import acquire
from .display import draw_overlay
from .io.report import write_csv, write_jumps_csv
from .io.video import FrameSource, VideoSink
from .pipeline import Pipeline


def build_parser():
    ap = argparse.ArgumentParser(prog="vbt", description="Barbell velocity from a side-view video.")
    ap.add_argument("source", help="video file, or webcam index such as 0")
    ap.add_argument("--out-dir", default="out", help="where the CSV and annotated video go")
    ap.add_argument("--mode", choices=["reps", "jump"], default="reps",
                    help="reps: barbell lifts (squat/bench/deadlift); jump: countermovement / loaded jumps")
    ap.add_argument("--bar", choices=["barbell", "trap"], default="barbell",
                    help="trap: bar held in the hands (trap/hex bar) - looser free-fall + stillness tests for jump mode")
    ap.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    ap.add_argument("--show", action="store_true", help="show a live window (needs a display)")
    ap.add_argument("--config", help="JSON file with threshold overrides")
    ap.add_argument("--init", metavar="X,Y,R", help="manual plate position/radius in px if auto-find fails")
    ap.add_argument("--path-secs", type=float, default=6.0, help="seconds of bar path drawn")
    g = ap.add_argument_group("thresholds (override Config / --config)")
    for f in dataclasses.fields(Config):
        g.add_argument("--" + f.name.replace("_", "-"), type=float, default=None, help=f"default {f.default}")
    return ap


def config_from_args(a) -> Config:
    cfg = Config.from_json(a.config) if a.config else Config()
    apply_bar_preset(cfg, a.bar)
    for f in dataclasses.fields(Config):
        v = getattr(a, f.name)
        if v is not None:
            setattr(cfg, f.name, type(f.default)(v))
    return cfg


def _jump_line(j) -> str:
    return (f"jump {j.number}: rise {j.rise_cm:.0f} cm  peak {j.peak_vel:.2f} m/s  "
            f"push mean {j.mean_prop_vel:.2f} m/s  dip {j.depth_cm:.0f} cm  vel-height {j.vel_height_cm:.0f} cm"
            + ("  [from rest: rise measured from start position]" if j.from_rest else ""))


def run(a) -> int:
    cfg = config_from_args(a)
    src = FrameSource(a.source)
    stem = "camera" if src.live else os.path.splitext(os.path.basename(a.source))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    csv_path = os.path.join(a.out_dir, f"{stem}_{'jumps' if a.mode == 'jump' else 'reps'}.csv")
    vid_path = os.path.join(a.out_dir, f"{stem}_annotated.mp4")

    jump = a.mode == "jump"
    pipe = Pipeline(cfg, a.mode)
    if a.init:
        x, y, r = (float(v) for v in a.init.split(","))
        pipe.seed(x, y, r)
    elif not src.live:
        seed = acquire(src.sample_gray(40), cfg.acquire_min_score)
        if seed is None:
            print("Could not find a plate-sized circle. Try --init X,Y,R (see README).", file=sys.stderr)
            return 2
        pipe.seed(*seed[:3])
        print(f"plate found: centre=({seed[0]:.0f},{seed[1]:.0f}) radius={seed[2]:.1f}px")
    sink = None if a.no_video else VideoSink(vid_path, src.fps, src.size)

    path = deque()
    reps_seen = []
    n, t_proc = 0, 0.0
    live_buf = []
    for frame, t in src:
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if pipe.tracker.pos is None:                       # live camera: acquire from the first ~2 s
            live_buf.append(gray)
            if t > 2.0:
                seed = acquire(live_buf[::max(1, len(live_buf) // 20)], cfg.acquire_min_score)
                live_buf.clear()
                if seed: pipe.seed(*seed[:3])
            continue
        res = pipe.process(gray, t)
        for r in res.new_reps:
            reps_seen.append(r)
            print(f"rep {r.number}: mean {r.mean_vel:.2f} m/s  peak {r.peak_vel:.2f} m/s  "
                  f"ROM {r.rom_cm:.0f} cm  loss {r.vel_loss_pct:.0f}%", flush=True)
        for j in res.new_jumps:
            print(_jump_line(j), flush=True)
        if res.det is not None:
            path.append((t, res.det.x, res.det.y))
        while path and t - path[0][0] > a.path_secs:
            path.popleft()
        t_proc += time.perf_counter() - t0
        n += 1
        if sink or a.show:
            vis = draw_overlay(frame, res.det, [(x, y) for _, x, y in path], pipe.reps.reps, t,
                                jumps=pipe.jumps.jumps if jump else None)
            if sink: sink.write(vis)
            if a.show:
                cv2.imshow("vbt", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")): break
    for r in pipe.finish():
        reps_seen.append(r)
        print(_jump_line(r) if jump else
              f"rep {r.number}: mean {r.mean_vel:.2f} m/s  peak {r.peak_vel:.2f} m/s  "
              f"ROM {r.rom_cm:.0f} cm  loss {r.vel_loss_pct:.0f}%", flush=True)
    src.release()
    if sink: sink.release()
    if a.show: cv2.destroyAllWindows()

    if jump:
        write_jumps_csv(csv_path, pipe.jumps.jumps)
        rej = pipe.jumps.rejected
        print(f"\n{len(pipe.jumps.jumps)} jumps, {len(rej)} rejected candidates"
              + "".join(f"\n  rejected apex at t={t:.1f}s: {why}" for t, why in rej))
    else:
        write_csv(csv_path, pipe.reps.reps)
        rej = pipe.reps.rejected
        print(f"\n{len(pipe.reps.reps)} reps, {len(rej)} rejected candidates"
              + ("".join(f"\n  rejected t={q.t_start:.1f}-{q.t_end:.1f}s: {q.reason} (ROM {q.rom_cm:.0f} cm)" for q in rej)))
    if pipe.scale.m_per_px:
        print(f"scale: {pipe.scale.m_per_px * 1000:.3f} mm/px (plate radius {pipe.scale.radius_px:.1f}px)")
    print(f"tracking lost on {pipe.n_lost}/{pipe.n_frames} frames; processing speed "
          f"{n / max(t_proc, 1e-9):.1f} fps (tracking + rep logic + drawing)")
    print(f"wrote {csv_path}" + ("" if a.no_video else f" and {vid_path}"))
    return 0


def main(argv=None):
    sys.exit(run(build_parser().parse_args(argv)))
