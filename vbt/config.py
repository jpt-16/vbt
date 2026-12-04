"""All tunable thresholds live here so they can be changed from the CLI or a JSON file."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields


@dataclass
class Config:
    # --- scale reference -------------------------------------------------
    plate_mm: float = 450.0          # diameter of the reference plate (45 lb / 20 kg Olympic)

    # --- rep detection (all configurable) -------------------------------
    min_rom_cm: float = 20.0         # reject "reps" whose vertical travel is smaller (re-rack, wobble)
    min_conc_s: float = 0.25         # reject concentric phases shorter than this
    max_conc_s: float = 8.0          # ...or longer than this (walkout, adjusting)
    min_peak_vel: float = 0.10       # m/s - slower than this is not a lift (re-rack, drifting)
    max_horiz_ratio: float = 1.0     # reject if horizontal travel / vertical travel exceeds this
    turn_cm: float = 3.0             # direction change needed to count as a turn (wobble filter)
    settle_s: float = 0.6            # bar still at the top this long => the rise is over
    conc_vel_floor: float = 0.05     # m/s - concentric starts/ends where velocity crosses this
    smooth_window_s: float = 0.20    # Savitzky-Golay window for position/velocity
    max_gap_s: float = 0.5           # reject a rep if tracking was lost longer than this inside it

    # --- jumps (--mode jump) ---------------------------------------------
    min_jump_cm: float = 8.0         # reject apexes less than this above the standing level
    jump_fit_s: float = 0.12         # half-width of the free-fall (parabola) fit around the apex
    jump_fit_tol_cm: float = 1.5     # max RMS misfit of that fit => "really in free fall"
    jump_curv_tol: float = 0.35      # free-fall check: fitted curvature must be within this fraction of g
    jump_alt_peak_vel: float = 0.0   # >0: an apex that fails the free-fall test still counts if peak velocity >= this (m/s)
    jump_smooth_s: float = 0.12      # smoothing for jump velocities (shorter: jumps are fast)
    still_cm: float = 1.5            # bar height varies less than this over 0.25 s => standing still

    # --- tracking --------------------------------------------------------
    track_min_score: float = 0.35    # min rim support (0..1) to accept a detection while tracking
    scale_min_score: float = 0.40    # min rim support for a detection to feed the plate-size (scale) estimate
    acquire_min_score: float = 0.45  # min rim support when first picking the plate out of the video
    radius_tol: float = 0.15         # accepted radius deviation from running estimate
    reacquire_after: int = 15        # consecutive missed frames before a wide search
    scale_window: int = 300          # detections used for the running scale median
    min_scale_samples: int = 15      # detections needed before scale is "ready"

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path) as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        bad = set(data) - known
        if bad:
            raise ValueError(f"unknown config keys: {sorted(bad)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


# Settings for a bar held in the hands (trap/hex bar): shallower dip, bar sways and lags the body in flight,
# so the free-fall test is looser; hang sway makes "standing still" looser too.
BAR_PRESETS = {
    "barbell": {},
    "trap": dict(min_jump_cm=5.0, jump_fit_tol_cm=2.0, jump_curv_tol=0.4, jump_alt_peak_vel=1.5, still_cm=2.0, turn_cm=2.5),
}


def apply_bar_preset(cfg: "Config", bar: str) -> "Config":
    for k, v in BAR_PRESETS[bar].items():
        setattr(cfg, k, v)
    return cfg
