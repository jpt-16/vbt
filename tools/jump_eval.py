"""Accuracy of the jump metrics on simulated physics trajectories (no video): error vs. exact truth
for different frame rates / jump heights, with 3 mm position noise. Run: python tools/jump_eval.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from make_synthetic import Scenario, jump_set, jump_truth
from vbt.config import Config
from vbt.core.jumps import JumpDetector

MPP = 0.003
print(f"{'fps':>4} {'flight-h':>9} | {'n ok':>5} | {'rise err (cm)':>16} | {'peak vel err':>13} | {'mean prop err':>14} | {'depth err cm':>13}")
for fps in (30, 60, 120, 240):
    for vto in (1.8, 2.6, 3.2):
        errs, found, total = [], 0, 0
        for seed in range(15):
            sc = Scenario(lift="jump", n_reps=3, rom_m=0.3, jump_vto=vto, wobble_m=0.002, seed=seed, fps=fps)
            y, tot, jumps = jump_set(sc); truth = jump_truth(sc, y, jumps)
            t = np.arange(0, tot, 1 / fps); ym = y(t) + np.random.default_rng(seed).normal(0, 0.003, len(t))
            det = JumpDetector(Config()); out = []
            for ti, yi in zip(t, ym): out += det.update(ti, 0, -yi / MPP, MPP)
            out += det.flush(MPP)
            total += len(truth); found += len(out) if len(out) == len(truth) else 0
            if len(out) == len(truth):
                errs += [(o.rise_cm - tr["rise_cm"], o.peak_vel - tr["peak_vel_mps"],
                          o.mean_prop_vel - tr["mean_prop_vel_mps"], o.depth_cm - tr["depth_cm"]) for o, tr in zip(out, truth)]
        e = np.array(errs)
        f = lambda c, k=1.0: f"{e[:, c].mean() * k:+6.2f} ±{e[:, c].std() * k:4.2f}"
        print(f"{fps:>4} {100 * vto**2 / 19.62:7.1f}cm | {found}/{total} | {f(0):>16} | {f(1):>13} | {f(2):>14} | {f(3):>13}")
