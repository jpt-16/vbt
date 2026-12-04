import numpy as np
import pytest

from make_synthetic import Scenario, jump_set, jump_truth
from vbt.config import Config
from vbt.core.jumps import JumpDetector

MPP = 0.003


def run(sc, fps, noise_m=0.003, seed=0):
    sc.fps = fps
    y, total, jumps = jump_set(sc)
    truth = jump_truth(sc, y, jumps)
    t = np.arange(0, total, 1 / fps)
    rng = np.random.default_rng(seed)
    ym = y(t) + rng.normal(0, noise_m, len(t))
    det = JumpDetector(Config())
    out = []
    for ti, yi in zip(t, ym):
        out += det.update(ti, 0.0, -yi / MPP, MPP)
    out += det.flush(MPP)
    return det, out, truth


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_counts_and_rise(fps):
    sc = Scenario(lift="jump", n_reps=3, rom_m=0.30, jump_vto=2.6, wobble_m=0.0)
    det, jumps, truth = run(sc, fps)
    assert len(jumps) == 3, (fps, det.rejected)
    for j, tr in zip(jumps, truth):
        assert abs(j.rise_cm - tr["rise_cm"]) < 2.0
        assert abs(j.peak_vel - tr["peak_vel_mps"]) < 0.25
        assert abs(j.depth_cm - tr["depth_cm"]) < 3.0


def test_squat_reps_are_not_jumps():
    """A slow squat top is not free fall."""
    fps = 30
    t = np.arange(0, 12, 1 / fps)
    y = 0.25 * (1 - np.cos(2 * np.pi * t / 4.0)) / 2 * 2 * 1.0   # 4 s squat cycles, 0.5 m
    det = JumpDetector(Config())
    out = []
    for ti, yi in zip(t, y):
        out += det.update(ti, 0, -yi / MPP, MPP)
    out += det.flush(MPP)
    assert out == []


def test_small_hop_rejected_and_configurable():
    sc = Scenario(lift="jump", n_reps=1, rom_m=0.2, jump_vto=1.0, wobble_m=0.0)   # ~5 cm flight + 5 cm heel rise
    det, jumps, _ = run(sc, 60)
    assert len(jumps) == 1 and jumps[0].rise_cm > 9           # 10 cm rise passes the default 8 cm
    det2 = JumpDetector(Config(min_jump_cm=15))
    sc.fps = 60
    y, total, _ = jump_set(sc)
    for ti in np.arange(0, total, 1 / 60):
        det2.update(ti, 0, -y(np.array([ti]))[0] / MPP, MPP)
    det2.flush(MPP)
    assert det2.jumps == [] and det2.rejected


def run_bar(sc, fps, bar, seed=0):
    from vbt.config import apply_bar_preset
    y, total, jumps = jump_set(sc)
    truth = jump_truth(sc, y, jumps)
    t = np.arange(0, total, 1 / fps)
    ym = y(t) + np.random.default_rng(seed).normal(0, 0.003, len(t))
    det = JumpDetector(apply_bar_preset(Config(), bar))
    out = []
    for ti, yi in zip(t, ym):
        out += det.update(ti, 0.0, -yi / MPP, MPP)
    return out + det.flush(MPP), truth


@pytest.mark.parametrize("dead_stop", [False, True])
def test_trap_bar_with_sway(dead_stop):
    """Shallow dip or dead-stop start, 1 cm bar sway: all 3 jumps found, none invented, rise within 2 cm."""
    for seed in range(4):
        sc = Scenario(lift="jump", n_reps=3, rom_m=0.2, jump_vto=2.3, wobble_m=0.010, seed=seed, fps=60,
                      dead_stop=dead_stop)
        out, truth = run_bar(sc, 60, "trap", seed)
        assert len(out) == 3, (dead_stop, seed, [round(j.t_apex, 2) for j in out])
        for j, tr in zip(out, truth):
            assert abs(j.rise_cm - tr["rise_cm"]) < 2.0
            assert j.from_rest == dead_stop


def test_dead_stop_vel_height_is_closer_to_flight_height_than_rise():
    sc = Scenario(lift="jump", n_reps=1, rom_m=0.22, jump_vto=2.2, wobble_m=0.002, seed=1, fps=60, dead_stop=True)
    out, truth = run_bar(sc, 60, "trap")
    flight = truth[0]["flight_height_cm"]
    assert abs(out[0].vel_height_cm - flight) < abs(out[0].rise_cm - flight)
