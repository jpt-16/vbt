import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


@pytest.fixture(scope="session")
def short_video(tmp_path_factory):
    """A ~16 s synthetic squat (3 reps + unrack/re-rack) so the test-suite needs no binary fixtures."""
    from make_synthetic import Scenario, render
    d = tmp_path_factory.mktemp("synthetic")
    sc = Scenario(name="short", lift="squat", seed=7, size=(640, 360), plate_px=100, n_reps=3, rom_m=0.45,
                  down_s=1.4, top_pause_s=0.6, clutter=2)
    return render(sc, str(d)), str(d)
