"""Run the whole pipeline on synthetic scenarios and report accuracy + speed.

    python tools/run_benchmark.py --videos videos --n-random 12 --report docs/validation_results.md

SYNTHETIC ONLY: ground truth is the analytic trajectory used to render each video. This validates the
vision pipeline (detection, scale from a 450 mm plate, smoothing, 30/60 fps sampling), not agreement with
a physical reference device. Use tools/validate.py with your own recordings for that.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from make_synthetic import PRESETS, Scenario, render  # noqa: E402
from validate import compare  # noqa: E402
from vbt.config import Config  # noqa: E402
from vbt.core.tracker import acquire  # noqa: E402
from vbt.display import draw_overlay  # noqa: E402
from vbt.io.report import write_csv  # noqa: E402
from vbt.io.video import FrameSource  # noqa: E402
from vbt.pipeline import Pipeline  # noqa: E402


def random_scenarios(n, base_seed=100):
    out = []
    for i in range(n):
        r = np.random.default_rng(base_seed + i)
        lift = ["squat", "bench", "deadlift"][i % 3]
        fps = 60.0 if i % 4 == 3 else 30.0
        out.append(Scenario(
            name=f"rand{base_seed}_{i:02d}_{lift}", lift=lift, seed=base_seed + i, fps=fps,
            n_reps=int(r.integers(3, 6)), rom_m={"squat": 0.5, "bench": 0.38, "deadlift": 0.6}[lift] * r.uniform(0.85, 1.1),
            up_s=r.uniform(0.7, 1.6), down_s=r.uniform(1.4, 2.4), bottom_pause_s=r.choice([0.0, 0.0, 1.0]),
            wobble_m=r.uniform(0.002, 0.010), brightness=r.uniform(0.55, 1.15), gradient=r.uniform(0, 0.8),
            flicker=r.uniform(0, 0.06), noise=r.uniform(2, 8), blur=r.uniform(0.2, 1.0), yaw_deg=r.uniform(0, 25),
            clutter=int(r.integers(0, 7)), plate_px=r.uniform(100, 190), bg_gray=int(r.integers(100, 170)),
            plate_gray=int(r.integers(25, 70)), bg_motion=bool(r.integers(0, 2))))
    return out


def run_one(video, cfg, draw=False):
    src = FrameSource(video)
    t0 = time.perf_counter()
    seed = acquire(src.sample_gray(40), cfg.acquire_min_score)
    t_acq = time.perf_counter() - t0
    pipe = Pipeline(cfg)
    if seed is None:
        return None, dict(acq=t_acq, fps=0.0, lost=1.0, plate="not found", pipe=pipe)
    pipe.seed(*seed[:3])
    path, tp, n = [], 0.0, 0
    for frame, t in src:
        a = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = pipe.process(gray, t)
        if draw:
            if res.det is not None: path.append((res.det.x, res.det.y))
            draw_overlay(frame, res.det, path[-120:], pipe.reps.reps, t)
        tp += time.perf_counter() - a
        n += 1
    pipe.finish()
    src.release()
    return pipe, dict(acq=t_acq, fps=n / tp, lost=pipe.n_lost / max(pipe.n_frames, 1),
                      plate=f"r={seed[2]:.0f}px", rpx=pipe.scale.radius_px)


def job(args):
    sc, videos = args
    path = os.path.join(videos, f"{sc.name}.mp4")
    if not os.path.exists(path):
        render(sc, videos)
    return sc.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--out", default="out/bench")
    ap.add_argument("--n-random", type=int, default=12)
    ap.add_argument("--report", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100, help="base seed of the random scenarios")
    ap.add_argument("--no-presets", action="store_true", help="only the random scenarios (held-out run)")
    a = ap.parse_args()
    os.makedirs(a.videos, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    scs = ([] if a.no_presets else list(PRESETS.values())) + random_scenarios(a.n_random, a.seed)
    with cf.ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(job, [(s, a.videos) for s in scs]))

    cfg = Config()
    rows, all_err, counts_ok, peak_err, rom_err = [], [], 0, [], []
    for sc in scs:
        video = os.path.join(a.videos, f"{sc.name}.mp4")
        pipe, info = run_one(video, cfg)
        csv_path = os.path.join(a.out, f"{sc.name}_reps.csv")
        write_csv(csv_path, pipe.reps.reps)
        truth = os.path.join(a.videos, f"{sc.name}_truth.csv")
        print(f"\n=== {sc.name}  ({sc.lift}, {sc.fps:.0f} fps, {sc.size[0]}x{sc.size[1]}, plate {sc.plate_px:.0f}px, "
              f"yaw {sc.yaw_deg:.0f}, noise {sc.noise:.0f}, bright {sc.brightness:.2f}) plate found: {info['plate']}")
        r = compare(csv_path, truth)
        counts_ok += r["count_ok"]
        rows.append((sc, r, info, pipe))
    n = len(rows)
    print("\n" + "=" * 70)
    print(f"REP COUNT correct on {counts_ok}/{n} sets ({100 * counts_ok / n:.0f}%)")
    mae = [r["mae"] for _, r, _, _ in rows if not np.isnan(r["mae"])]
    print(f"mean-velocity MAE per set: median {np.median(mae):.3f}, worst {np.max(mae):.3f} m/s")
    tot_ok = sum(r["within_tol"] for _, r, _, _ in rows); tot_m = sum(r["n_matched"] for _, r, _, _ in rows)
    print(f"reps within 0.05 m/s: {tot_ok}/{tot_m} ({100 * tot_ok / max(tot_m, 1):.0f}%)")
    fps = [i["fps"] for _, _, i, _ in rows if i["fps"] > 0]
    print(f"processing speed (tracking + rep logic): median {np.median(fps):.0f} fps, min {np.min(fps):.0f} fps")

    if a.report:
        os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
        with open(a.report, "w") as f:
            f.write("# Validation results (synthetic videos)\n\n")
            f.write("Generated by `tools/run_benchmark.py`. Ground truth = analytic trajectory used to render each video, "
                    "so this tests the vision pipeline, **not** agreement with a physical reference device.\n\n")
            f.write(f"* Rep count correct: **{counts_ok}/{n} sets ({100 * counts_ok / n:.0f}%)**\n")
            f.write(f"* Reps with mean-velocity error <= 0.05 m/s: **{tot_ok}/{tot_m} ({100 * tot_ok / max(tot_m, 1):.0f}%)**\n")
            f.write(f"* Per-set mean-velocity MAE: median {np.median(mae):.3f} m/s, worst {np.max(mae):.3f} m/s\n")
            f.write(f"* Speed (tracking + rep logic, one CPU core, full-res frames): median {np.median(fps):.0f} fps, min {np.min(fps):.0f} fps\n\n")
            f.write("| scenario | lift | fps | res | plate px | yaw | bright | noise | true reps | found | MAE m/s | bias | max err | proc fps |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
            for sc, r, i, _ in rows:
                f.write(f"| {sc.name} | {sc.lift} | {sc.fps:.0f} | {sc.size[0]}x{sc.size[1]} | {sc.plate_px:.0f} | {sc.yaw_deg:.0f} | "
                        f"{sc.brightness:.2f} | {sc.noise:.0f} | {r['n_true']} | {r['n_pred']}{'' if r['count_ok'] else ' ✗'} | "
                        f"{r['mae']:.3f} | {r['bias']:+.3f} | {r['max_abs']:.3f} | {i['fps']:.0f} |\n")
        print("wrote", a.report)


if __name__ == "__main__":
    main()
