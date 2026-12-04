import os
import socket

import pytest

from validate import compare
from vbt.cli import build_parser, run


def run_cli(video, out, *extra):
    return run(build_parser().parse_args([video, "--out-dir", str(out), *extra]))


def test_end_to_end_counts_and_accuracy(short_video, tmp_path):
    video, d = short_video
    assert run_cli(video, tmp_path) == 0
    res = compare(str(tmp_path / "short_reps.csv"), os.path.join(d, "short_truth.csv"), verbose=False)
    assert res["count_ok"], res
    assert res["max_abs"] < 0.08, res          # loose bound; tools/run_benchmark.py reports the real numbers


def test_outputs_only_csv_and_annotated_video(short_video, tmp_path):
    video, _ = short_video
    run_cli(video, tmp_path)
    assert sorted(os.listdir(tmp_path)) == ["short_annotated.mp4", "short_reps.csv"]


def test_no_network_used(short_video, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network socket opened")
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    video, _ = short_video
    assert run_cli(video, tmp_path, "--no-video") == 0


def test_thresholds_configurable_from_cli(short_video, tmp_path):
    video, _ = short_video
    run_cli(video, tmp_path, "--no-video", "--min-rom-cm", "80")         # nothing is 80 cm
    assert len(open(tmp_path / "short_reps.csv").read().strip().splitlines()) == 1   # header only
