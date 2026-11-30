"""Thermal person detections with RealSense depth, in the colour camera's optical frame. No ROS here.

The OAK Thermal has no depth of its own, so each thermal YOLO box takes its distance from the
RealSense depth (aligned to colour), exactly as thermal_fusion/distance_compare.py does it:

  1. the depth image is back-projected in the colour optical frame and projected into the thermal
     image through the thermal_fusion calibration (pose colour -> thermal + thermal lens model),
     giving for every thermal pixel the colour-frame Z of the nearest surface it sees;
  2. the box's distance is the 30th percentile of that Z over the central 50 % x 60 % of the box
     (the nearest surface when a far person and the wall behind are both in it);
  3. the ray from the thermal lens through the box centre is followed until it reaches that Z in
     the colour frame: that is the person's 3D position.

The result is a rgbd.core PersonDetection in the COLOUR optical frame (x right, y down, z forward),
with the RGB-D detector's covariance model, so a thermal person can be used like a camera person.
Without usable depth the detection is a BEARING (direction from the thermal lens, expressed in the
colour frame; the lenses are ~15 cm apart, which does not matter for a direction).
"""
import math
import sys

import numpy as np

from .fusion_imports import ROOT

for _sub in ("thermal_fusion", "thermal"):
    _path = str(ROOT / _sub)
    if _path not in sys.path:
        sys.path.append(_path)

import calibration as thermal_calibration                               # noqa: E402  thermal_fusion/
from distance_compare import (REGION_H, REGION_W, box_mask, distance_from_depth,  # noqa: E402
                              ref_z_in_thermal, undistort_normalised)
from geometry import backproject                                        # noqa: E402

from rgbd.core import BEARING, POSITION, PersonDetection, PipelineConfig  # noqa: E402
from rgbd.core.pipeline import position_covariance                      # noqa: E402

DEFAULT_CALIBRATION = thermal_calibration.DEFAULT_PATH


class ThermalGeometry:
    """Calibration-derived constants: thermal intrinsics, colour -> thermal transform, lens pose."""

    def __init__(self, cal):
        self.cal = cal
        self.intr = cal.intrinsics()
        self.color_to_thermal = cal.depth_to_thermal()          # 4x4, colour optical -> thermal optical
        rot, t = self.color_to_thermal[:3, :3], self.color_to_thermal[:3, 3]
        self.rot_thermal_to_color = rot.T
        self.lens_in_color = -rot.T @ t                         # thermal lens position, colour frame
        self.h_fov = self._h_fov()

    @classmethod
    def load(cls, path=None):
        return cls(thermal_calibration.load(path or DEFAULT_CALIBRATION))

    def _h_fov(self):
        """Horizontal field of view through the lens model (the edges of the middle row)."""
        intr = self.intr
        n = undistort_normalised([[-0.5, intr.cy], [intr.width - 0.5, intr.cy]], intr)
        return float(abs(math.atan(n[1, 0]) - math.atan(n[0, 0])))

    def ray_in_color(self, u, v):
        """Unit direction (colour frame) of the ray from the thermal lens through thermal pixel (u, v)."""
        n = undistort_normalised([[u, v]], self.intr)[0]
        d = self.rot_thermal_to_color @ np.array([n[0], n[1], 1.0])
        return d / np.linalg.norm(d)

    def zmap(self, depth_m, depth_intr):
        """Colour-frame Z of the nearest surface seen by every thermal pixel (NaN = no depth).

        depth_m: depth aligned to colour (metres, 0 = invalid); depth_intr: its fx, fy, cx, cy
        (for a downsampled image, the intrinsics scaled to match)."""
        points = backproject(depth_m, depth_intr, stride=1)
        return ref_z_in_thermal(points, self.color_to_thermal, self.intr)


def thermal_detection(bbox_xywh, confidence, geometry, zmap=None, config=None, edge_margin_px=2.0):
    """One thermal YOLO box (raw thermal pixels x, y, w, h) -> rgbd.core PersonDetection, colour frame.

    zmap: ThermalGeometry.zmap of a recent depth image, or None (no depth: BEARING).
    """
    config = config or PipelineConfig()
    intr = geometry.intr
    x, y, w, h = (float(v) for v in bbox_xywh)
    direction = geometry.ray_in_color(x + w / 2.0 - 0.5, y + h / 2.0 - 0.5)
    bearing_std = math.atan((w / 2.0) / intr.fx)
    truncated = (x <= edge_margin_px or y <= edge_margin_px or x + w >= intr.width - edge_margin_px
                 or y + h >= intr.height - edge_margin_px)
    bbox = (x, y, x + w, y + h)

    z, coverage = None, 0.0
    if zmap is not None:
        z, coverage = distance_from_depth(box_mask((x, y, w, h), zmap.shape, REGION_W, REGION_H), zmap)
    position = None
    if z is not None and direction[2] > 1e-6:
        s = (z - geometry.lens_in_color[2]) / direction[2]
        if s > 0:
            position = geometry.lens_in_color + s * direction
    if position is None:
        return PersonDetection(type=BEARING, bbox=bbox, confidence=float(confidence), position=None,
                               bearing=direction, bearing_std=bearing_std, depth_valid_ratio=float(coverage),
                               covariance=None, truncated=truncated)
    return PersonDetection(type=POSITION, bbox=bbox, confidence=float(confidence), position=position,
                           bearing=position / np.linalg.norm(position), bearing_std=bearing_std,
                           depth_valid_ratio=float(coverage), covariance=position_covariance(position, config),
                           truncated=truncated)


def thermal_detections(boxes, geometry, zmap=None, config=None):
    """[(bbox_xywh, confidence), ...] -> [PersonDetection, ...] (colour optical frame)."""
    return [thermal_detection(b, c, geometry, zmap, config) for b, c in boxes]


def depth_from_image(data, width, height, encoding):
    """sensor_msgs/Image payload (16UC1 millimetres or 32FC1 metres) -> float32 metres (0 = invalid)."""
    if encoding in ("16UC1", "mono16"):
        return np.frombuffer(bytes(data), dtype=np.uint16).reshape(height, width).astype(np.float32) / 1000.0
    if encoding == "32FC1":
        depth = np.frombuffer(bytes(data), dtype=np.float32).reshape(height, width).copy()
        depth[~np.isfinite(depth)] = 0.0
        return depth
    raise ValueError(f"unsupported depth encoding {encoding!r} (want 16UC1 or 32FC1)")


def depth_to_image_bytes(depth_m, stride=1):
    """Depth in metres -> (uint16 millimetre array downsampled by stride, for a 16UC1 Image)."""
    small = np.asarray(depth_m, dtype=np.float32)[::stride, ::stride]
    mm = np.clip(np.nan_to_num(small, nan=0.0) * 1000.0, 0, 65535)
    return np.ascontiguousarray(mm.astype(np.uint16))
