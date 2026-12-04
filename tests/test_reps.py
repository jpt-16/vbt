import numpy as np
from vbt.config import Config
from vbt.core.reps import RepDetector

MPP = 0.002   # 2 mm / px


def minjerk(s): return 10 * s**3 - 15 * s**4 + 6 * s**5


def run(y_m, fps=30, cfg=None, x_m=None):
    cfg = cfg or Config()
    det = RepDetector(cfg)
    reps = []
    for i, ym in enumerate(y_m):
        xm = 0.0 if x_m is None else x_m[i]
        reps += det.update(i / fps, xm / MPP, -ym / MPP, MPP)
    reps += det.flush(MPP)
    return det, reps


def build(segments, fps=30):
    """segments: list of (duration_s, y_start, y_end) joined with min-jerk motion; y in metres."""
    ys = []
    for d, a, b in segments:
        n = max(int(d * fps), 1)
        s = np.arange(n) / n
        ys.append(a + (b - a) * minjerk(s))
    ys.append([segments[-1][2]])
    return np.concatenate(ys)


def squat(n_reps, rom=0.5, up=1.0, down=1.8, hold=0.8):
    segs = [(1.0, 0.0, 0.0)]
    for _ in range(n_reps):
        segs += [(down, 0.0, -rom), (up, -rom, 0.0), (hold, 0.0, 0.0)]
    return segs


def test_counts_clean_reps():
    det, reps = run(build(squat(5)))
    assert len(reps) == 5
    assert all(0.45 < r.rom_cm / 100 < 0.51 for r in reps)
    assert abs(reps[0].mean_vel - 0.5) < 0.12   # 0.5 m in ~1 s (minus tails)
    assert reps[0].vel_loss_pct == 0.0


def test_velocity_loss_with_fatigue():
    segs = [(1, 0, 0)]
    for up in (0.8, 1.0, 1.3):
        segs += [(1.5, 0, -0.5), (up, -0.5, 0), (0.8, 0, 0)]
    _, reps = run(build(segs))
    assert [round(r.vel_loss_pct) for r in reps][0] == 0
    assert reps[2].vel_loss_pct > reps[1].vel_loss_pct > 0


def test_rejects_wobble_and_small_rerack():
    wob = [(1, 0, 0), (0.4, 0, 0.015), (0.4, 0.015, 0), (0.4, 0, 0.015), (0.4, 0.015, 0)]   # 1.5 cm wobble
    rerack = [(1, 0, 0), (0.6, 0, 0.12), (0.6, 0.12, 0.0)]                                    # 12 cm
    _, reps = run(build(wob + squat(2) + rerack))
    assert len(reps) == 2


def test_thresholds_are_configurable():
    segs = [(1, 0, 0), (1.5, 0, -0.15), (0.8, -0.15, 0), (1, 0, 0)]   # 15 cm "rep"
    assert len(run(build(segs))[1]) == 0
    assert len(run(build(segs), cfg=Config(min_rom_cm=10))[1]) == 1
    quick = [(1, 0, 0), (0.5, 0, -0.4), (0.15, -0.4, 0), (1, 0, 0)]   # 0.15 s up
    d, r = run(build(quick))
    assert len(r) == 0 and d.rejected[0].reason in ("too short", "ROM too small")
    assert len(run(build(quick), cfg=Config(min_conc_s=0.05))[1]) == 1


def test_bottom_pause_does_not_dilute_velocity():
    paused = [(1, 0, 0), (1.5, 0, -0.5), (2.0, -0.5, -0.5), (1.0, -0.5, 0), (1, 0, 0)]
    nopause = [(1, 0, 0), (1.5, 0, -0.5), (1.0, -0.5, 0), (1, 0, 0)]
    a = run(build(paused))[1]; b = run(build(nopause))[1]
    assert len(a) == len(b) == 1
    assert abs(a[0].mean_vel - b[0].mean_vel) < 0.03


def test_rerack_with_horizontal_travel_rejected():
    y = build([(1, 0, 0), (1.0, 0, 0.25), (1, 0.25, 0.25)])           # 25 cm lift-off...
    x = np.concatenate([np.zeros(30), np.linspace(0, 0.6, 30), np.full(len(y) - 60, 0.6)])  # ...sliding 60 cm
    assert len(run(y, x_m=x[:len(y)])[1]) == 0
