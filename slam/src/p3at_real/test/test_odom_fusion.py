"""Tests for the wheel + gyro odometry core (scripts/odom_fusion.py). No ROS needed:

    python3 -m pytest slam/src/p3at_real/test/test_odom_fusion.py
"""
import importlib.util
import math
import random
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    'odom_fusion', Path(__file__).resolve().parents[1] / 'scripts' / 'odom_fusion.py')
of = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(of)

WHEEL_DT = 0.1     # p2os ~10 Hz
IMU_DT = 1 / 750   # L2 IMU


def run(core, seconds, v, w_wheel, w_gyro, t0=0.0, noise=0.0, imu=True, wheels=True, seed=1):
    """Feed `seconds` of constant wheel (v, w_wheel) and gyro (w_gyro + noise) data from t0."""
    rnd = random.Random(seed)
    t, next_wheel = t0, t0
    end = t0 + seconds
    while t < end:
        if wheels and t >= next_wheel:
            core.wheel(t, v, w_wheel)
            next_wheel += WHEEL_DT
        if imu:
            core.gyro(t, w_gyro + rnd.gauss(0.0, noise))
        t += IMU_DT if imu else WHEEL_DT / 10
    return end


def test_still_robot_does_not_move_and_learns_the_gyro_bias():
    core = of.WheelGyroOdom()
    end = run(core, 30.0, v=0.0, w_wheel=0.0, w_gyro=0.01, noise=0.1)  # biased, shaken gyro
    x, y, yaw, v, w = core.pose(end)
    assert (x, y, yaw) == (0.0, 0.0, 0.0)
    assert core.bias == pytest.approx(0.01, abs=0.003)


def test_straight_drive_uses_wheel_distance_and_removes_the_bias():
    core = of.WheelGyroOdom()
    t = run(core, 10.0, 0.0, 0.0, w_gyro=0.01, noise=0.1)          # learn the bias at rest
    t = run(core, 10.0, v=0.3, w_wheel=0.0, w_gyro=0.01, t0=t, noise=0.1)
    x, y, yaw, _, _ = core.pose(t)
    assert x == pytest.approx(3.0, abs=0.05)
    assert abs(y) < 0.05
    assert abs(math.degrees(yaw)) < 1.0


def test_turn_on_the_spot_takes_heading_from_the_gyro_not_the_slipping_wheels():
    core = of.WheelGyroOdom()
    t = run(core, 5.0, 0.0, 0.0, 0.0)
    t = run(core, 5.0, v=0.0, w_wheel=0.24, w_gyro=0.17, t0=t)     # wheels over-report (8 Dec)
    x, y, yaw, _, _ = core.pose(t)
    assert yaw == pytest.approx(0.85, abs=0.02)
    assert math.hypot(x, y) < 1e-9                                 # no forward motion invented


def test_without_imu_heading_comes_from_the_wheels():
    core = of.WheelGyroOdom(wheel_yaw_scale=0.7)
    t = run(core, 2.0, 0.0, 0.0, 0.0, imu=False)
    t = run(core, 5.0, v=0.0, w_wheel=0.2, w_gyro=0.0, t0=t, imu=False)
    _, _, yaw, _, _ = core.pose(t)
    assert yaw == pytest.approx(0.7 * 0.2 * 5.0, abs=0.05)


def test_stale_wheels_stop_forward_motion():
    core = of.WheelGyroOdom()
    t = run(core, 2.0, 0.0, 0.0, 0.0)
    t = run(core, 2.0, v=0.3, w_wheel=0.0, w_gyro=0.0, t0=t)
    x_before = core.pose(t)[0]
    t = run(core, 3.0, 0.3, 0.0, 0.0, t0=t, wheels=False)          # p2os goes quiet
    assert core.pose(t)[0] - x_before < 0.3 * 0.6                  # at most wheel_timeout_s of travel


def test_no_pose_change_in_the_first_still_period_even_with_a_big_bias():
    core = of.WheelGyroOdom()
    run(core, 3.0, 0.0, 0.0, w_gyro=0.086)                         # the bad 3 Dec RKO-LIO start
    assert core.pose(3.0)[:3] == (0.0, 0.0, 0.0)


def test_gyro_before_the_first_wheel_message_does_not_turn_the_robot():
    core = of.WheelGyroOdom()
    t = run(core, 60.0, 0.0, 0.0, w_gyro=0.02, noise=0.1, wheels=False)   # p2os syncing (8 Dec: 65 s)
    assert core.pose(t)[:3] == (0.0, 0.0, 0.0)
    assert core.bias == pytest.approx(0.02, abs=0.003)                   # ... and the bias is learnt
    t = run(core, 5.0, v=0.0, w_wheel=0.2, w_gyro=0.22, t0=t)            # then a real turn
    assert core.pose(t)[2] == pytest.approx(1.0, abs=0.03)


def test_quat_rotate_upside_down():
    q = (1.0, 0.0, 0.0, 0.0)                                       # 180 deg about x
    assert of.quat_rotate(q, (0.0, 0.0, 1.0)) == pytest.approx((0.0, 0.0, -1.0))


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


# static TFs recorded on 8 Dec 15:28 (lidar.launch.py, lidar_upside_down:=true)
BASE_TO_IMU = (0.014847, -0.017647, 0.000262, 0.999734)       # mount roll/pitch only, no flip
IMU_TO_LIDAR = (1.0, 0.0, 0.0, 0.0)                            # the upside-down flip


def test_upside_down_gyro_yaw_has_the_right_sign_in_the_lidar_frame():
    """8 Dec: the gyro shares the lidar's axes, so an anticlockwise turn of the robot reads as -z on the
    dome-down L2. Rotated with base <- unilidar_lidar (gyro_frame) it must come out positive."""
    w = 0.3
    raw = (0.0, 0.0, -w)
    base_to_lidar = _quat_mul(BASE_TO_IMU, IMU_TO_LIDAR)
    assert of.quat_rotate(base_to_lidar, raw)[2] == pytest.approx(w, abs=0.01)
    # the old lookup (unilidar_imu) gave the inverted heading seen on 8 Dec
    assert of.quat_rotate(BASE_TO_IMU, raw)[2] == pytest.approx(-w, abs=0.01)
