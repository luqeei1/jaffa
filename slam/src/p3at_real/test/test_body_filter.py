"""Tests for the robot-body crop (scripts/body_filter.py). No ROS needed:

    python3 -m pytest slam/src/p3at_real/test/test_body_filter.py
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    'body_filter', Path(__file__).resolve().parents[1] / 'scripts' / 'body_filter.py')
bf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bf)

# base_link <- unilidar_lidar on 8 Dec (lidar.launch.py, lidar_upside_down:=true): mount rotation, then
# the mount offset and the upside-down flip
R_BASE_IMU = bf.quat_to_matrix((0.014847, -0.017647, 0.000262, 0.999734))
R_LIDAR = R_BASE_IMU @ bf.quat_to_matrix((1.0, 0.0, 0.0, 0.0))
T_LIDAR = R_BASE_IMU @ np.array([0.247878, -0.040947, 1.142182])


def to_lidar(points_base):
    """base_link points -> the dome-down lidar's frame (what the driver publishes)."""
    return (np.asarray(points_base, dtype=float) - T_LIDAR) @ R_LIDAR


def make_cloud(points, extra=None, point_step=20):
    """Raw PointCloud2-style bytes: float32 x, y, z at 0, 4, 8, a float32 `time` at 12, 4 spare bytes."""
    n = len(points)
    rows = np.zeros((n, point_step), dtype=np.uint8)
    xyz = np.asarray(points, dtype=np.float32)
    for k in range(3):
        rows[:, 4 * k:4 * k + 4] = xyz[:, k:k + 1].copy().view(np.uint8)
    t = np.asarray(extra if extra is not None else np.arange(n), dtype=np.float32).reshape(n, 1)
    rows[:, 12:16] = t.view(np.uint8)
    return rows.tobytes()


def read_cloud(data, point_step=20):
    rows = np.frombuffer(data, dtype=np.uint8).reshape(-1, point_step)
    xyz = np.stack([rows[:, 4 * k:4 * k + 4].copy().view(np.float32)[:, 0] for k in range(3)], axis=1)
    t = rows[:, 12:16].copy().view(np.float32)[:, 0]
    return xyz, t


def test_body_points_go_and_the_room_stays():
    body = [(0.0, 0.0, 0.6),        # mast
            (0.1, 0.5, 0.4),        # the part that sticks out on the left
            (-0.3, -0.2, 0.05)]     # low on the rear right, above the floor
    room = [(2.0, 0.0, 0.3),        # wall ahead
            (0.0, -0.8, 0.3),       # beside the robot, outside the box
            (0.2, 0.0, -0.11),      # floor under the robot: floor returns are kept
            (0.0, 0.0, 1.6)]        # above the box
    pts = to_lidar(body + room)
    data, kept = bf.crop_points(make_cloud(pts), len(pts), 20, (0, 4, 8), R_LIDAR, T_LIDAR, bf.DEFAULT_BOX)
    assert kept == len(room)
    xyz, t = read_cloud(data)
    assert xyz == pytest.approx(to_lidar(room).astype(np.float32), abs=1e-5)
    assert list(t) == [3.0, 4.0, 5.0, 6.0]           # other fields (per-point time) travel with each point


def test_nan_points_are_kept_and_an_empty_cloud_is_fine():
    pts = np.array([[math.nan, math.nan, math.nan], to_lidar([(0.0, 0.0, 0.6)])[0]])
    data, kept = bf.crop_points(make_cloud(pts), 2, 20, (0, 4, 8), R_LIDAR, T_LIDAR, bf.DEFAULT_BOX)
    assert kept == 1 and np.isnan(read_cloud(data)[0]).all()
    data, kept = bf.crop_points(b'', 0, 20, (0, 4, 8), R_LIDAR, T_LIDAR, bf.DEFAULT_BOX)
    assert (data, kept) == (b'', 0)


def test_box_edges_follow_the_parameters():
    box = (-1.0, 1.0, -1.0, 1.0, 0.0, 1.0)
    pts = np.array([[0.5, 0.5, 0.5], [1.5, 0.0, 0.5]])
    keep = bf.outside_box(pts, np.eye(3), np.zeros(3), box)
    assert list(keep) == [False, True]
