from __future__ import annotations

import csv

FIELDS = ["rep", "t_start_s", "t_end_s", "mean_vel_mps", "peak_vel_mps", "rom_cm", "vel_loss_pct"]


def write_csv(path: str, reps) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in reps:
            w.writerow([r.number, f"{r.t_start:.3f}", f"{r.t_end:.3f}", f"{r.mean_vel:.3f}",
                        f"{r.peak_vel:.3f}", f"{r.rom_cm:.1f}", f"{r.vel_loss_pct:.1f}"])


JUMP_FIELDS = ["jump", "t_apex_s", "rise_cm", "peak_vel_mps", "mean_prop_vel_mps", "depth_cm", "vel_height_cm", "from_rest"]


def write_jumps_csv(path: str, jumps) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(JUMP_FIELDS)
        for j in jumps:
            w.writerow([j.number, f"{j.t_apex:.3f}", f"{j.rise_cm:.1f}", f"{j.peak_vel:.3f}",
                        f"{j.mean_prop_vel:.3f}", f"{j.depth_cm:.1f}", f"{j.vel_height_cm:.1f}", int(j.from_rest)])


def read_csv(path: str) -> list[dict]:
    with open(path) as f:
        return [{k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]
