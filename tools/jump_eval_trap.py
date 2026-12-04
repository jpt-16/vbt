"""Trap-bar style jumps (shallow dip, strong bar sway, optional dead-stop start): default vs --bar trap.
Trajectory-level simulation, 3 mm position noise. Run: python tools/jump_eval_trap.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from make_synthetic import Scenario, jump_set, jump_truth
from vbt.config import Config, apply_bar_preset
from vbt.core.jumps import JumpDetector
MPP = 0.003
print(f"{'case':<22}{'fps':>4} {'preset':>8} | counts ok | rise err cm (bias, MAE, max) | peak vel MAE | push vel bias")
for dead in (False, True):
    for sway in (0.004, 0.012, 0.02):
        for fps in (60, 120):
            for bar in ("barbell", "trap"):
                ok = n = 0; E = []
                for seed in range(12):
                    sc = Scenario(lift="jump", n_reps=3, rom_m=0.20, jump_vto=2.3, wobble_m=sway, seed=seed, fps=fps, dead_stop=dead)
                    y, tot, jumps = jump_set(sc); truth = jump_truth(sc, y, jumps)
                    t = np.arange(0, tot, 1 / fps); ym = y(t) + np.random.default_rng(seed).normal(0, 0.003, len(t))
                    det = JumpDetector(apply_bar_preset(Config(), bar)); out = []
                    for ti, yi in zip(t, ym): out += det.update(ti, 0, -yi / MPP, MPP)
                    out += det.flush(MPP)
                    n += 1; ok += len(out) == len(truth)
                    if len(out) == len(truth):
                        E += [(o.rise_cm - r["rise_cm"], o.peak_vel - r["peak_vel_mps"], o.mean_prop_vel - r["mean_prop_vel_mps"]) for o, r in zip(out, truth)]
                e = np.array(E) if E else np.zeros((1, 3))
                print(f"{'dead-stop' if dead else 'dip'} sway {sway*100:>4.1f}cm {fps:>4} {bar:>8} | {ok:>3}/{n:<3}   | {e[:,0].mean():+5.2f} {np.abs(e[:,0]).mean():5.2f} {np.abs(e[:,0]).max():5.2f}        | {np.abs(e[:,1]).mean():.3f}        | {e[:,2].mean():+.3f}")
