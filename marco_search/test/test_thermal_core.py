"""thermal_core: thermal boxes + RealSense depth -> people in the colour optical frame (no camera, no ROS)."""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")          # thermal_fusion/distance_compare imports OpenCV
pytest.importorskip("yaml")

from marco_search import thermal_core as tc  # noqa: E402
from geometry import project, transform_points  # noqa: E402  (thermal_fusion/, on sys.path via thermal_core)

from rgbd.core import BEARING, POSITION, Intrinsics  # noqa: E402

# A 640x480 colour camera, depth downsampled by 2 as person_node publishes it.
FULL = Intrinsics(fx=615.0, fy=615.0, cx=320.0, cy=240.0, width=640, height=480)
STRIDE = 2
SMALL = Intrinsics(fx=FULL.fx / STRIDE, fy=FULL.fy / STRIDE, cx=FULL.cx / STRIDE, cy=FULL.cy / STRIDE,
                   width=FULL.width // STRIDE, height=FULL.height // STRIDE)


@pytest.fixture(scope="module")
def geo():
    return tc.ThermalGeometry.load()          # the real calibration (rational lens, measured mount)


def thermal_box_around(geo, point_color, w=20, h=50):
    """Thermal box (x, y, w, h) centred on where a colour-frame point lands in the thermal image."""
    u, v, _, ok = project(transform_points(geo.color_to_thermal, np.array([point_color])), geo.intr)
    assert ok[0], "test point must be inside the thermal image"
    return (float(u[0]) + 0.5 - w / 2.0, float(v[0]) + 0.5 - h / 2.0, float(w), float(h))


def depth_scene(person_box_full=None, person_z=None, wall_z=4.0):
    """Full-resolution depth (wall, optionally a nearer person rectangle), downsampled like person_node."""
    depth = np.full((FULL.height, FULL.width), wall_z, np.float32)
    if person_box_full is not None:
        x1, y1, x2, y2 = person_box_full
        depth[y1:y2, x1:x2] = person_z
    return tc.depth_from_image(tc.depth_to_image_bytes(depth, STRIDE).tobytes(),
                               SMALL.width, SMALL.height, "16UC1")


def test_depth_image_round_trip_in_millimetres():
    depth = np.array([[0.0, 1.2345], [3.0, 70.0]], np.float32)       # 70 m saturates at 65.535 m
    back = tc.depth_from_image(tc.depth_to_image_bytes(depth).tobytes(), 2, 2, "16UC1")
    assert back[0, 0] == 0.0
    assert back[0, 1] == pytest.approx(1.234, abs=1e-3)
    assert back[1, 1] == pytest.approx(65.535, abs=1e-3)


def test_float_depth_image_keeps_metres_and_zeroes_nan():
    depth = np.array([[2.5, np.nan]], np.float32)
    back = tc.depth_from_image(depth.tobytes(), 2, 1, "32FC1")
    assert back.tolist() == [[2.5, 0.0]]


def test_unsupported_encoding_is_refused():
    with pytest.raises(ValueError):
        tc.depth_from_image(b"\x00" * 4, 1, 1, "rgb8")


@pytest.mark.parametrize("point", [(0.0, 0.0, 3.0), (0.6, -0.2, 2.5), (-0.8, 0.3, 3.5)])
def test_position_recovered_on_a_flat_wall(geo, point):
    """Everything at the same depth: the box's 3D position is the point that made the box."""
    point = np.array(point)
    zmap = geo.zmap(depth_scene(wall_z=point[2]), SMALL)
    det = tc.thermal_detection(thermal_box_around(geo, point), 0.8, geo, zmap)
    assert det.type == POSITION
    assert det.position[2] == pytest.approx(point[2], abs=0.01)
    # half a thermal pixel at 3.5 m is ~1 cm; allow for the box-centre rounding
    assert np.linalg.norm(det.position - point) < 0.05
    assert det.depth_valid_ratio > 0.9
    assert np.linalg.norm(det.bearing) == pytest.approx(1.0)


def test_person_in_front_of_the_wall_uses_the_person_depth(geo):
    person = np.array([0.2, 0.0, 2.0])
    u = int(FULL.fx * person[0] / person[2] + FULL.cx)
    v = int(FULL.fy * person[1] / person[2] + FULL.cy)
    zmap = geo.zmap(depth_scene((u - 60, v - 150, u + 60, v + 150), person_z=2.0, wall_z=5.0), SMALL)
    det = tc.thermal_detection(thermal_box_around(geo, person, w=24, h=60), 0.9, geo, zmap)
    assert det.type == POSITION
    assert det.position[2] == pytest.approx(2.0, abs=0.02)


def test_covariance_is_the_rgbd_model(geo):
    point = np.array([0.0, 0.0, 3.0])
    zmap = geo.zmap(depth_scene(wall_z=3.0), SMALL)
    det = tc.thermal_detection(thermal_box_around(geo, point), 0.8, geo, zmap)
    cov = det.covariance
    assert cov.shape == (3, 3)
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert np.allclose(cov, tc.position_covariance(det.position, tc.PipelineConfig()))


def test_no_depth_gives_a_bearing_towards_the_person(geo):
    point = np.array([0.5, 0.0, 3.0])
    det = tc.thermal_detection(thermal_box_around(geo, point), 0.7, geo, zmap=None)
    assert det.type == BEARING and det.position is None and det.covariance is None
    # direction from the thermal lens; the lens sits ~28 cm from the colour lens (10 Dec mount:
    # 25 cm down, 12 cm left, 2 cm back), up to ~5.3 deg at 3 m (was ~15 cm and < 5 deg)
    angle = math.acos(np.clip(det.bearing @ (point / np.linalg.norm(point)), -1, 1))
    assert angle < math.radians(6)


def test_box_on_invalid_depth_gives_a_bearing(geo):
    zmap = geo.zmap(depth_scene(wall_z=0.0), SMALL)            # 0 = no depth anywhere
    det = tc.thermal_detection(thermal_box_around(geo, np.array([0.0, 0.0, 3.0])), 0.7, geo, zmap)
    assert det.type == BEARING
    assert det.depth_valid_ratio == 0.0


def test_truncated_and_bbox_corners(geo):
    det = tc.thermal_detection((0.0, 50.0, 30.0, 60.0), 0.6, geo, zmap=None)
    assert det.truncated
    assert det.bbox == (0.0, 50.0, 30.0, 110.0)
    inside = tc.thermal_detection((100.0, 50.0, 30.0, 60.0), 0.6, geo, zmap=None)
    assert not inside.truncated


def test_h_fov_is_plausible_for_the_oak_thermal(geo):
    assert math.radians(60) < geo.h_fov < math.radians(110)


def test_several_boxes(geo):
    zmap = geo.zmap(depth_scene(wall_z=3.0), SMALL)
    boxes = [(thermal_box_around(geo, np.array([0.0, 0.0, 3.0])), 0.9),
             (thermal_box_around(geo, np.array([0.7, 0.0, 3.0])), 0.5)]
    dets = tc.thermal_detections(boxes, geo, zmap)
    assert [d.type for d in dets] == [POSITION, POSITION]
    assert dets[1].position[0] > dets[0].position[0]
