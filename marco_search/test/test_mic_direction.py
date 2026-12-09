"""Maths of scripts/mic_direction_test.py (no ROS needed)."""
import importlib.util
import random
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "mic_direction_test", Path(__file__).resolve().parents[1] / "scripts" / "mic_direction_test.py")
md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md)

ANGLES = [0, 45, 90, 135, 180, -135, -90, -45]


def sounds(model, offset, noise=5.0, n=3, seed=1):
    rnd = random.Random(seed)
    sign = 1 if model == "normal" else -1
    return [(a, md.wrap_deg(sign * a + offset + rnd.gauss(0, noise))) for a in ANGLES for _ in range(n)]


def test_constant_offset_is_found_and_the_yaw_fix_cancels_it():
    r = md.fit(sounds("normal", 25.0))
    assert r["normal"]["offset_deg"] == pytest.approx(25.0, abs=3.0)
    assert r["normal"]["rms_deg"] < 10.0 and r["mirrored"]["rms_deg"] > 40.0
    lines, new_yaw = md.verdict(r, 180.0)
    assert new_yaw == pytest.approx(155.0, abs=3.0)                 # 180 - 25
    assert any(f"MIC_YAW_DEG={new_yaw:.0f} " in l for l in lines)


def test_offset_across_plus_minus_180_wraps():
    r = md.fit(sounds("normal", 175.0))
    assert abs(md.wrap_deg(r["normal"]["offset_deg"] - 175.0)) < 3.0
    _, new_yaw = md.verdict(r, 180.0)
    assert abs(md.wrap_deg(new_yaw - 5.0)) < 3.0


def test_a_mirrored_board_is_reported_not_fixed_with_a_yaw():
    r = md.fit(sounds("mirrored", 30.0))
    lines, new_yaw = md.verdict(r, 180.0)
    assert new_yaw is None and "MIRRORED" in lines[0]


def test_small_offset_means_no_change():
    lines, new_yaw = md.verdict(md.fit(sounds("normal", 2.0, noise=2.0)), 180.0)
    assert new_yaw is None and any("is fine" in l for l in lines)


def test_per_angle_table_and_empty_input():
    t = md.per_angle([(90, 100.0), (90, 110.0), (-90, -95.0)])
    assert t[90]["n"] == 2 and t[90]["error_deg"] == pytest.approx(15.0, abs=0.1)
    assert t[-90]["error_deg"] == pytest.approx(-5.0)
    assert md.verdict(md.fit([]), 180.0) == (["No sounds recorded."], None)
