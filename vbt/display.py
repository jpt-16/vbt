"""On-screen results: draws the tracked point, bar path and the per-rep panel onto a frame.

Pure drawing (cv2 primitives on a numpy image); showing it in a window or writing it to a file is the
caller's job, so the same HUD can be re-used on an embedded display or rewritten natively for a phone.
"""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE, GREY, GREEN, AMBER, RED = (245, 245, 245), (170, 170, 170), (90, 220, 110), (60, 190, 250), (80, 80, 240)


def _text(img, s, org, scale, color=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_overlay(frame, det, path_pts, reps, t, show_secs=4.0, max_prev=6, jumps=None):
    """frame: BGR image modified in place and returned. reps: list[Rep] completed so far."""
    H, W = frame.shape[:2]
    k = H / 720.0

    # bar path + tracked point
    if len(path_pts) > 1:
        pts = np.array(path_pts, np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], False, (0, 215, 255), max(2, int(3 * k)), cv2.LINE_AA)
    if det is not None:
        cv2.circle(frame, (int(det.x), int(det.y)), int(det.r), (90, 220, 110), max(1, int(2 * k)), cv2.LINE_AA)
        cv2.circle(frame, (int(det.x), int(det.y)), max(3, int(6 * k)), (0, 0, 255), -1, cv2.LINE_AA)

    if jumps is not None:
        return _jump_panel(frame, jumps, t, k, show_secs, max_prev)
    # panel
    n_prev = min(max(len(reps) - 1, 0), max_prev)
    pw, ph = int(430 * k), int((250 + 26 * n_prev + (24 if n_prev else 0)) * k) if reps else int(80 * k)
    panel = frame[int(12 * k):int(12 * k) + ph, int(12 * k):int(12 * k) + pw]
    if panel.size:
        panel[:] = (panel * 0.35).astype(np.uint8)
    x0, y = int(28 * k), int(48 * k)
    if not reps:
        _text(frame, "Waiting for first rep...", (x0, y + int(20 * k)), 0.8 * k, GREY)
        return frame
    r = reps[-1]
    fresh = (t - r.t_end) < show_secs
    _text(frame, f"REP {r.number}", (x0, y), 1.5 * k, GREEN if fresh else WHITE, 2)
    y += int(62 * k)
    _text(frame, f"{r.mean_vel:.2f}", (x0, y), 2.3 * k, WHITE, 3)
    _text(frame, "m/s mean", (x0 + int(230 * k), y), 0.8 * k, GREY)
    y += int(44 * k)
    loss_col = GREEN if r.vel_loss_pct < 10 else AMBER if r.vel_loss_pct < 20 else RED
    _text(frame, f"peak {r.peak_vel:.2f} m/s", (x0, y), 0.9 * k)
    y += int(36 * k)
    _text(frame, f"ROM {r.rom_cm:.0f} cm", (x0, y), 0.9 * k)
    y += int(36 * k)
    _text(frame, f"vel loss {r.vel_loss_pct:.0f}%", (x0, y), 0.9 * k, loss_col)
    y += int(40 * k)
    cv2.line(frame, (x0, y - int(18 * k)), (x0 + pw - int(40 * k), y - int(18 * k)), GREY, 1)
    _text(frame, "#   mean  peak  ROM  loss", (x0, y), 0.5 * k, GREY)
    for p in reversed(reps[:-1][-max_prev:]):
        y += int(26 * k)
        _text(frame, f"{p.number:<2d}  {p.mean_vel:.2f}  {p.peak_vel:.2f}  {p.rom_cm:3.0f}  {p.vel_loss_pct:3.0f}%",
              (x0, y), 0.55 * k, GREY)
    return frame


def _jump_panel(frame, jumps, t, k, show_secs, max_prev):
    n_prev = min(max(len(jumps) - 1, 0), max_prev)
    pw, ph = int(430 * k), int((250 + 26 * n_prev + (24 if n_prev else 0)) * k) if jumps else int(80 * k)
    panel = frame[int(12 * k):int(12 * k) + ph, int(12 * k):int(12 * k) + pw]
    if panel.size:
        panel[:] = (panel * 0.35).astype(np.uint8)
    x0, y = int(28 * k), int(48 * k)
    if not jumps:
        _text(frame, "Waiting for first jump...", (x0, y + int(20 * k)), 0.8 * k, GREY)
        return frame
    j = jumps[-1]
    _text(frame, f"JUMP {j.number}", (x0, y), 1.5 * k, GREEN if (t - j.t_apex) < show_secs else WHITE, 2)
    y += int(62 * k)
    _text(frame, f"{j.rise_cm:.0f}", (x0, y), 2.3 * k, WHITE, 3)
    _text(frame, "cm rise", (x0 + int(150 * k), y), 0.8 * k, GREY)
    y += int(44 * k)
    _text(frame, f"peak vel {j.peak_vel:.2f} m/s", (x0, y), 0.9 * k)
    y += int(36 * k)
    _text(frame, f"push mean {j.mean_prop_vel:.2f} m/s", (x0, y), 0.9 * k)
    y += int(36 * k)
    _text(frame, "from rest" if j.from_rest else f"dip depth {j.depth_cm:.0f} cm", (x0, y), 0.9 * k,
          AMBER if j.from_rest else WHITE)
    y += int(40 * k)
    if n_prev:
        cv2.line(frame, (x0, y - int(18 * k)), (x0 + pw - int(40 * k), y - int(18 * k)), GREY, 1)
        _text(frame, "#   rise  peak  push  dip", (x0, y), 0.5 * k, GREY)
    for p in reversed(jumps[:-1][-max_prev:]):
        y += int(26 * k)
        _text(frame, f"{p.number:<2d}  {p.rise_cm:3.0f}   {p.peak_vel:.2f}  {p.mean_prop_vel:.2f}  {p.depth_cm:3.0f}",
              (x0, y), 0.55 * k, GREY)
    return frame
