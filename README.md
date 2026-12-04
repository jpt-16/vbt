# vbt – camera-based barbell velocity tracker (prototype)

Give it a side-on video of a squat, bench or deadlift. It finds the 45 lb (450 mm) plate, uses the plate's
size as the ruler (no manual measuring), splits the set into reps (or, with `--mode jump`, jumps) and reports for each rep:
**mean concentric velocity (m/s), peak velocity (m/s), range of motion (cm), velocity loss vs. rep 1 (%)**.
Output: a CSV, an annotated video (tracked point, bar path, big per-rep numbers + previous reps), and the
same numbers printed after each rep. Runs on a laptop CPU, no GPU, nothing is sent over the network, and the
annotated video is the only video file written.

> **Status: prototype, validated on synthetic video only.** I could not test on real lifts or a reference
> device here. The numbers in "Measured results" prove the vision/rep-logic chain works on rendered scenes
> with known truth; they say nothing yet about real gyms. See "Known limitations" and
> "What I need from you" before trusting it on real data.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # numpy + OpenCV (use opencv-python-headless on a server/Pi without a display)
python -m pytest -q tests              # optional: ~20 s, renders a short synthetic clip
```
Python 3.10+. No other dependencies (no scipy, no deep-learning framework).

## Run

```bash
python -m vbt path/to/set.mp4                  # -> out/set_reps.csv + out/set_annotated.mp4, prints each rep
python -m vbt path/to/set.mp4 --show           # also open a live window (q / Esc to quit)
python -m vbt 0 --show                         # live webcam (index 0); plate is found in the first ~2 s
python -m vbt set.mp4 --no-video               # CSV only (fastest)
python -m vbt set.mp4 --init 640,380,95        # auto-find failed? give plate centre x,y and radius in px
python -m vbt set.mp4 --min-rom-cm 30 --min-conc-s 0.4        # change thresholds (see below)
python -m vbt set.mp4 --config my_thresholds.json             # or put them in a JSON file
```
CSV columns: `rep, t_start_s, t_end_s, mean_vel_mps, peak_vel_mps, rom_cm, vel_loss_pct`.
The program also prints the scale it derived (mm/px) and how many frames lost the plate. **Always glance at
the annotated video once: the green circle must sit on the plate's outer edge. If it doesn't, the scale is
wrong and every number is wrong** (use `--init`).

### Rep definitions
* **Concentric phase** = the upward run around the bar's peak velocity where velocity stays above `conc_vel_floor` (0.05 m/s).
* **Mean velocity** = concentric displacement / concentric time. **Peak** = max of the smoothed velocity. **ROM** = vertical bar travel in that phase.
* **Velocity loss** = `(1 − mean_i / mean_1) × 100`, measured against the first *accepted* rep.
* Reps are reported when the top of the rise is confirmed (bar turns around or rests `settle_s` at the top), i.e. shortly after lockout.

### False-rep rejection (all thresholds configurable: CLI flag = name with dashes, or JSON key)
| threshold (default) | rejects |
|---|---|
| `min_rom_cm` (20) | re-rack / unrack lift-off, adjustments, wobble, partial twitches |
| `min_conc_s` (0.25) / `max_conc_s` (8) | bumps and jerks / walkouts and slow drifts |
| `min_peak_vel` (0.10 m/s) | bar creeping back onto hooks |
| `max_horiz_ratio` (1.0) | movements that are mostly sideways (walkout, moving the bar over the chest) |
| `turn_cm` (3) | direction changes smaller than this are ignored (bar wobble never splits or creates a rep) |
| `max_gap_s` (0.5) | reps during which tracking was lost for longer |

Rejected candidates are listed in the console with the reason (e.g. `rejected t=1.4-1.9s: ROM too small (ROM 7 cm)`
for the unrack). Unit tests for wobble, re-rack, horizontal walk, short jerks and bottom pauses are in `tests/test_reps.py`.
Plain-text list of every setting: `python -m vbt --help`, or `vbt/config.py`.

## Jump mode (`--mode jump`)
```bash
python -m vbt jumps.mp4 --mode jump          # -> out/jumps_jumps.csv + annotated video, prints each jump
```
For countermovement / loaded jumps (e.g. jump squats with the bar on your back) where the **plate is visible and
tracked**, per jump you get: **rise (cm)**, **peak velocity**, **mean push velocity** (start of the push to takeoff, m/s)
and **dip depth (cm)**. A jump is only counted if the bar is in free fall around its apex (a parabola with
curvature ≈ −g fits), so squat reps, re-racks and bounces are rejected. Thresholds: `min_jump_cm`, `jump_fit_s`,
`jump_fit_tol_cm`, `jump_smooth_s`, `still_cm` (all in `vbt/config.py` / `--help`).

* **"Rise" is not the same number a flight-time jump mat or app reports.** It is the apex height above your standing
  level and so *includes the heel/toe rise at takeoff* (typically 3–8 cm). Flight-time height would be roughly
  rise − heel rise.
* I deliberately do **not** report flight-time height: from one tracked point the takeoff instant is ambiguous
  (acceleration eases into free fall instead of snapping), and in simulation a window-based flight time overestimated
  height by up to ~10 cm. A foot/ground signal (pose tracking of the feet) is needed for that.
* **Bodyweight jumps with no bar/plate in view are not supported yet** (there is no plate to track or to give the scale).
  Options: wear/hold a plate, or add body-pose tracking (a next step).
* Use 60 fps or better for jumps (240 fps slo-mo is even better); film from the side, whole jump in frame.

### Trap (hex) bar jumps: `--bar trap`
```bash
python -m vbt trapbar_jumps.mp4 --mode jump --bar trap
```
A bar held in the hands behaves differently from a bar on the back, so the preset changes: shallower dips are accepted
(`min_jump_cm` 5), the free-fall test is looser because the bar sways/lags in your hands (tolerance 2 cm / 0.4 g),
"standing still" is judged on a heavily smoothed signal (hang sway no longer hides the standing level), and an apex that
fails the free-fall test still counts if the bar reaches ≥1.5 m/s (`jump_alt_peak_vel`). Every jump also has to move
fast enough for its rise (≈√(2g·height)), which rejects the slow post-landing "recovery tops".
* **Dead-stop jumps** (bar starts resting on the floor, no standing period): rise is measured **from the starting position**,
  so it includes the pull (≈ 20–30 cm extra) and is flagged `from_rest` in the console/CSV/display. For these, use the
  **`vel_height_cm`** column (peak²/2g), which in simulation ran ~3–6 cm above true flight height, versus ~25+ cm too high for "rise".
* Measured on simulated trap-bar trajectories (`python tools/jump_eval_trap.py`, 12 sets × 3 jumps per row, 3 mm noise):
  with ≤1.2 cm of bar sway, **12/12 sets correct at 60 and 120 fps for both dip and dead-stop starts**, rise error ≤0.6 cm
  (mean abs). With 2 cm of violent sway only 5–8 of 12 sets are fully right. The sway model is my invention (a sinusoid), not
  measured from real trap-bar footage, so real behaviour may differ either way. An end-to-end rendered dead-stop clip found 3/3 jumps.
* Trap-bar deadlift **reps** (not jumps) already work in the normal rep mode (`python -m vbt clip.mp4`).

Measured (synthetic, `python tools/run_benchmark.py --jumps 8 --videos videos`; 8 videos × 3 jumps, 30/60/120 fps, noise, yaw, clutter):
jump count correct on **8/8 sets**; rise bias −0.13 cm, MAE 0.54 cm, worst 1.9 cm; peak velocity MAE 0.073 m/s
(worst 0.30); mean push velocity bias +0.13 m/s (MAE 0.13, worst 0.35 – the "push ends" point is blurry at 30 fps);
dip depth MAE 0.69 cm. Trajectory-only physics sim (`python tools/jump_eval.py`, 30–240 fps, 16–52 cm flight height):
rise error ≤ 0.3 cm everywhere. Like everything above this is simulated; truth uses the same definitions as the code.

## How to record good test video
* **Camera**: exactly side-on, i.e. the lens axis perpendicular to the bar and level with the plate (roughly mid-height of the bar's travel). Tripod or something that cannot move. Landscape orientation.
* **Distance**: far enough that the plate stays in frame for the whole range of motion with margin (typically 2.5–4 m with a phone's main lens); the plate should be **at least ~100 px across** (more is better).
* **Which plate**: the 45 lb / 450 mm plate on the camera-side end of the bar, nothing hanging over its rim, collar not covering much of it. A different plate size? Pass `--plate-mm`.
* **Frame rate**: 60 fps if you can (30 fps works; peak velocity is underestimated more at 30). Fixed exposure, short shutter (bright light) to limit motion blur; avoid auto-exposure hunting.
* **Light/background**: plate should contrast with what is behind it (a black plate in front of a dark wall/black rubber is the hardest case). Avoid people walking across the shot and avoid other plates in the same size close to the bar's path.
* **Start/finish**: record a second or two of the bar still before and after the set, and include the unrack and re-rack (they are rejected automatically).
* **Don't** record from a corner, from above, or with the bar travelling toward/away from the lens.

## Measured results (read these with the caveats)

**Everything below is on synthetic videos** generated by `tools/make_synthetic.py` (dark plate on a bar, gym clutter incl. look-alike plates, a moving "head" distractor, lighting gradients/flicker, sensor noise, motion blur, camera yaw up to 25°, unrack/walkout/re-rack, pauses, wobble). Ground truth is the analytic trajectory, with the same concentric definition as the tracker. This tests the vision chain, **not agreement with a physical reference device** and not real-world visual complexity.

| set | target | result |
|---|---|---|
| **Held-out** battery (16 random scenarios, seeds never used while developing; run once) | ≥95% correct rep count | **16/16 sets (100%)** |
| same | mean velocity within ≈0.05 m/s | **66/68 reps (97%)**; per-set MAE median 0.006, worst 0.040 m/s; worst single rep 0.088 m/s |
| Development battery (4 named + 12 random; I tuned thresholds/priors while looking at these, so optimistic) | | 16/16 sets; 60/66 reps within 0.05 m/s; worst set MAE 0.056 m/s |
| **Speed** (4-core Xeon container, one thread, full-res frames, tracking + rep logic) | "reasonable" | median ≈340 fps, slowest 236 fps (≈240–330 fps including drawing and writing the annotated video); 960×540 |

Full tables: `docs/validation_heldout.md`, `docs/validation_dev_set.md`. Reproduce: `python tools/run_benchmark.py --videos videos --n-random 16 --seed 500 --no-presets --report docs/validation_heldout.md`.

The four named development videos (different lighting/angle/fps/resolution):

| video | conditions | rep count | mean-vel MAE | verdict |
|---|---|---|---|---|
| `squat_bright` | bright, perpendicular, 30 fps | 5/5 | 0.006 m/s | works |
| `bench_dim_yaw` | dim, noisy, 25° camera yaw, paused reps, wobble | 4/4 | 0.010 m/s | works |
| `deadlift_clutter_60fps` | 60 fps, lighting gradient + flicker, clutter, static look-alike plate, walker | 6/6 | 0.004 m/s | works (after a fix, below) |
| `squat_hard_lowres` | 640×480, 80 px plate, strong blur, low plate/wall contrast, 3° roll | 5/5 | **0.056 m/s** | **count right, velocities ~8% high** |

### Where it fails / bugs found while testing (all fixed unless stated)
* **Low plate/background contrast (not fixed)**: when the plate's outer edge is nearly the same tone as the wall, the radius is picked up at an inner edge (7% too small in `squat_hard_lowres`), so mean/peak velocity and ROM read ~8% high. Silent unless you check the green circle.
* **Deadlift mean-velocity bias (not fixed, cause not isolated)**: deadlift sets show a consistent +0.02 to +0.04 m/s bias while squats/benches are ~0. Slow, wobbly late reps are worst (bar wobble velocity ≈ the bar's mean speed, so "where the rise starts/ends" is ill-defined).
* **Peak velocity** is noisier than mean velocity (single-frame quantity; 30 fps). Errors of 0.05–0.09 m/s occur.
* *Fixed*: acquisition locked onto a stored, identical plate (static look-alike) → replaced the "appears in every frame" test with a rim-motion test; locked onto the lifter's head → prefer the largest moving round object; locked onto the plate's inner rings → grow-outward step; ROM/velocity biased by inner-rim edge → outermost-edge selection; camera yaw → radius measured from the vertical semi-axis.
* **Failure modes by design, untested on real data**: failed/stalled reps (a >3 cm drop mid-rise splits the rep), bar occluded by the lifter or spotter for >0.5 s, plate that is not 450 mm, camera not level/perpendicular, bar moving toward the camera, rolling-shutter skew, partially visible plate, two lifters.

## Known limitations
* **Not validated on real videos or against a reference device.** Definitions differ between devices (when concentric "starts/ends"), so expect an offset against GymAware/Vitruve/etc. even if tracking is perfect.
* **Scale = 450 mm per plate diameter, measured in the plane of the plate.** Perspective, yaw and wrong-plate-size errors scale every number. Yaw is handled (vertical radius); pitch and roll are not.
* Vertical axis = image vertical. A tilted camera under-reads velocity by cos(tilt) (3° ≈ 0.1%, 10° ≈ 1.5%) – small, but keep the camera level.
* 30 fps video attenuates and quantises peak velocity; use 60 fps for peak.
* Plate finding uses circle detection: round plates only, side-on. Live webcam acquisition (first ~2 s) is cruder than the file mode (which looks at the whole clip) – frame the plate clearly or use `--init`.
* **Live webcam mode (`python -m vbt 0`) is implemented but untested** – there was no camera in the development environment.
* Reps are reported a moment after lockout, not in real time during the rep.
* Single bar, single set per run. No exercise recognition.

## Validating against your own ground truth
```bash
python tools/validate.py out/set1_reps.csv truth/set1_truth.csv          # one video, per-rep errors
python tools/validate.py --pred-dir out --truth-dir truth --tol 0.05     # many videos: pairs <stem>_reps.csv with <stem>_truth.csv
```
Truth CSV: header `rep,mean_vel_mps` plus optionally `peak_vel_mps, rom_cm, t_end_s`. With `t_end_s` (seconds into the video when each concentric ended, from a stopwatch or the device's timestamps) reps are matched by time, so missing/extra reps are reported as `MISSED` / `EXTRA`; without it they are matched by order. Output: per-rep ref vs. measured mean/peak/ROM with errors, rep-count verdict per video, MAE/bias/max, and the % of sets with correct counts.

## Architecture (built to move to Jetson / Pi / phone)
```
vbt/core/        pure numpy/OpenCV logic, no files, windows or cameras
  tracker.py     acquire() plate from sampled frames; PlateTracker.process(gray, t) -> Detection
                 (Hough circle + radial rim fit; swap find_circles() for a neural detector if wanted)
  scale.py       plate radius (px) -> metres/pixel (running median)
  reps.py        online rep detector: RepDetector.update(t, x, y, m_per_px) -> [Rep]; numpy only
  signal.py      Savitzky-Golay smoothing in numpy (no scipy)
vbt/pipeline.py  Pipeline.process(gray, t) -> FrameResult(det, new_reps)   <- the one call a port needs
vbt/display.py   draws HUD onto an image (cv2 primitives only); caller decides where it goes
vbt/io/          video/camera input, annotated-video writer, CSV  <- replace per platform
vbt/cli.py       command line wiring
tools/           make_synthetic.py, run_benchmark.py, validate.py
```
Porting: `reps.py`, `scale.py`, `signal.py` and `config.py` only need numpy (easy to translate to C++/Kotlin/Swift); the tracker needs only a circle detector plus a small edge-sampling routine. On a Pi/Jetson, swap `io/` for the platform's camera API and keep `Pipeline`.

## Privacy
No network code is used (a test fails if any socket is opened). Input video is only read; the only files written are `<name>_reps.csv` and `<name>_annotated.mp4` in `--out-dir` (a test checks the directory contents). Use `--no-video` to write just the CSV.

## What I need from you to measure real accuracy
Record **at least 3 real sets** (different light/angle, e.g. a bright squat session, a dim-corner bench, a deadlift at 60 fps), ideally one with a velocity reference device running at the same time, and:
1. Filming: follow the recording guide above; keep the original files; note the fps.
2. Truth per set: reps' mean velocity from the reference device (or, with no device, the rep count and a stopwatch time for each concentric: write `rep,mean_vel_mps,t_end_s` – with only times, give distance travelled so velocity can be derived).
3. Also include one "bad" set: unrack and re-rack in frame, a paused rep, a rep with a bar wobble.
Then run `tools/validate.py`. I'd expect surprises (plate contrast, background, shadows) that the synthetic scenes don't contain.
