"""Compare the program's reps against ground truth and print the error for every rep.

Ground-truth CSV (one file per video) columns - only `mean_vel_mps` is required:
    rep, mean_vel_mps, [peak_vel_mps], [rom_cm], [t_end_s]
`t_end_s` (seconds into the video when the rep's concentric phase ended - e.g. from a stopwatch or a
reference device's timestamp) lets reps be matched by time instead of by order, which is what you want
when the program found extra or missing reps.

Single video:   python tools/validate.py out/set1_reps.csv truth/set1_truth.csv
Batch:          python tools/validate.py --pred-dir out --truth-dir truth        (matches <stem>_reps.csv / <stem>_truth.csv)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbt.io.report import read_csv  # noqa: E402


def match(pred, truth, t_tol=1.0):
    """Pair predicted and true reps. By end-time if both have it, else by order."""
    if pred and truth and "t_end_s" in truth[0] and "t_end_s" in pred[0]:
        pairs, used = [], set()
        for j, tr in enumerate(truth):
            cand = [(abs(p["t_end_s"] - tr["t_end_s"]), i) for i, p in enumerate(pred) if i not in used]
            if cand and min(cand)[0] <= t_tol:
                i = min(cand)[1]; used.add(i); pairs.append((pred[i], tr))
            else:
                pairs.append((None, tr))
        extra = [p for i, p in enumerate(pred) if i not in used]
        return pairs, extra
    n = min(len(pred), len(truth))
    pairs = [(pred[i], truth[i]) for i in range(n)] + [(None, t) for t in truth[n:]]
    return pairs, pred[n:]


def compare(pred_csv, truth_csv, tol=0.05, verbose=True):
    pred, truth = read_csv(pred_csv), read_csv(truth_csv)
    pairs, extra = match(pred, truth)
    errs = []
    if verbose:
        print(f"{'rep':>3} {'ref mean':>9} {'got mean':>9} {'err':>8} | {'ref peak':>8} {'got peak':>8} {'err':>7} | {'ref ROM':>7} {'got ROM':>7} {'err':>6}")
    for k, (p, t) in enumerate(pairs, 1):
        if p is None:
            if verbose: print(f"{k:>3} {t['mean_vel_mps']:9.3f} {'MISSED':>9}")
            continue
        e = p["mean_vel_mps"] - t["mean_vel_mps"]
        errs.append(e)
        if verbose:
            s = f"{k:>3} {t['mean_vel_mps']:9.3f} {p['mean_vel_mps']:9.3f} {e:+8.3f} | "
            if "peak_vel_mps" in t:
                s += f"{t['peak_vel_mps']:8.3f} {p['peak_vel_mps']:8.3f} {p['peak_vel_mps'] - t['peak_vel_mps']:+7.3f} | "
            if "rom_cm" in t:
                s += f"{t['rom_cm']:7.1f} {p['rom_cm']:7.1f} {p['rom_cm'] - t['rom_cm']:+6.1f}"
            print(s)
    for p in extra:
        if verbose: print(f"  EXTRA rep predicted: mean {p['mean_vel_mps']:.3f}")
    e = np.array(errs)
    res = dict(n_true=len(truth), n_pred=len(pred), count_ok=len(truth) == len(pred),
               mae=float(np.mean(np.abs(e))) if len(e) else float("nan"),
               bias=float(np.mean(e)) if len(e) else float("nan"),
               max_abs=float(np.max(np.abs(e))) if len(e) else float("nan"),
               within_tol=int(np.sum(np.abs(e) <= tol)), n_matched=len(e))
    if verbose:
        print(f"rep count: truth {res['n_true']}, got {res['n_pred']} -> {'OK' if res['count_ok'] else 'WRONG'}")
        print(f"mean-velocity error: MAE {res['mae']:.3f} m/s, bias {res['bias']:+.3f}, max {res['max_abs']:.3f}; "
              f"{res['within_tol']}/{res['n_matched']} reps within {tol} m/s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", nargs="?"); ap.add_argument("truth", nargs="?")
    ap.add_argument("--pred-dir"); ap.add_argument("--truth-dir")
    ap.add_argument("--tol", type=float, default=0.05, help="mean-velocity tolerance, m/s")
    a = ap.parse_args()
    if a.pred and a.truth:
        r = compare(a.pred, a.truth, a.tol)
        sys.exit(0 if r["count_ok"] and r["max_abs"] <= a.tol else 1)
    if not (a.pred_dir and a.truth_dir):
        ap.error("give PRED TRUTH, or --pred-dir and --truth-dir")
    ok_counts, allerr, tot = 0, [], 0
    for pf in sorted(glob.glob(os.path.join(a.pred_dir, "*_reps.csv"))):
        stem = os.path.basename(pf)[:-len("_reps.csv")]
        tf = os.path.join(a.truth_dir, f"{stem}_truth.csv")
        if not os.path.exists(tf):
            print(f"(no truth for {stem}, skipped)"); continue
        print(f"\n=== {stem}")
        r = compare(pf, tf, a.tol); tot += 1; ok_counts += r["count_ok"]
    print(f"\nrep count correct on {ok_counts}/{tot} sets ({100 * ok_counts / max(tot, 1):.0f}%)")
