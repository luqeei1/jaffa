#!/usr/bin/env python3
"""Drop the robot's own body from the lidar cloud before SLAM (/unilidar/cloud -> /unilidar/cloud/no_body).

Why (8 Dec). The dome-down L2 looks down onto the robot. The driver's range_min (0.3 m from the sensor)
only removes its housing and mount: about 2300 of the ~15600 points in each cloud are the robot body
(mast, camera, radar, the left-hand side up to y +0.58 m), measured on the 3 Dec 22:54 bag. Nav2's /scan
(range_min 0.55 m) and RTAB-Map's occupancy grid (Grid/Footprint*) already drop them, but RTAB-Map's
ICP scan matching, which corrects map -> odom, had no such filter. Body points move with the robot, so
they match best when the robot "has not moved" and pull every correction towards zero.

How. Each cloud is transformed into base_link with the static TF (looked up once) and every point inside
the box [min_x, max_x] x [min_y, max_y] x [min_z, max_z] (base_link, metres) is dropped. Whole points are
kept or dropped, so all fields survive (including the per-point `time` lidar_deskewing needs). Defaults:
x +-0.40, y -0.32..+0.62 (the body sticks out on the left), z -0.06..1.30. The floor is at about
z -0.11 (base_link is at axle height), so floor returns are kept.

Only RTAB-Map's input goes through here (slam.launch.py). Nav2 (/scan) and RKO-LIO keep the raw cloud.
"""
import math

import numpy as np

DEFAULT_BOX = (-0.40, 0.40, -0.32, 0.62, -0.06, 1.30)   # min_x, max_x, min_y, max_y, min_z, max_z


# ---------------------------------------------------------------------------------------- core (no ROS)


def quat_to_matrix(q):
    """3x3 rotation matrix of quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def outside_box(xyz, rotation, translation, box):
    """Boolean mask of the points (N x 3, cloud frame) that are NOT inside the box (base_link).
    rotation, translation: base_link <- cloud frame. NaN points count as outside (kept)."""
    min_x, max_x, min_y, max_y, min_z, max_z = box
    p = xyz @ np.asarray(rotation).T + np.asarray(translation)
    with np.errstate(invalid='ignore'):
        inside = ((p[:, 0] >= min_x) & (p[:, 0] <= max_x) & (p[:, 1] >= min_y) & (p[:, 1] <= max_y)
                  & (p[:, 2] >= min_z) & (p[:, 2] <= max_z))
    return ~inside


def crop_points(data, n_points, point_step, xyz_offsets, rotation, translation, box):
    """Raw PointCloud2 bytes -> (kept bytes, number kept). Points are point_step-byte rows with float32
    x, y, z at xyz_offsets."""
    rows = np.frombuffer(data, dtype=np.uint8, count=n_points * point_step).reshape(n_points, point_step)
    xyz = np.empty((n_points, 3), dtype=np.float32)
    for k, off in enumerate(xyz_offsets):
        xyz[:, k] = rows[:, off:off + 4].copy().view(np.float32)[:, 0]
    keep = outside_box(xyz.astype(np.float64), rotation, translation, box)
    return rows[keep].tobytes(), int(keep.sum())


# ---------------------------------------------------------------------------------------- ROS node


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2, PointField
    from tf2_ros import Buffer, TransformListener

    class BodyFilter(Node):
        def __init__(self):
            super().__init__('body_filter')
            p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
            self.base_frame = p('base_frame', 'base_link')
            self.box = tuple(float(p(k, v)) for k, v in zip(
                ('min_x', 'max_x', 'min_y', 'max_y', 'min_z', 'max_z'), DEFAULT_BOX))
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.tf = {}                          # cloud frame -> (rotation, translation): static, cached
            self.pub = self.create_publisher(PointCloud2, p('output', '/unilidar/cloud/no_body'), 5)
            self.create_subscription(PointCloud2, p('input', '/unilidar/cloud'), self.on_cloud,
                                     qos_profile_sensor_data)
            self.n_clouds = self.n_in = self.n_out = 0
            self.create_timer(30.0, self.report)
            self.get_logger().info(f'body_filter: dropping points inside x {self.box[0]:+.2f}..{self.box[1]:+.2f}, '
                                   f'y {self.box[2]:+.2f}..{self.box[3]:+.2f}, z {self.box[4]:+.2f}..'
                                   f'{self.box[5]:+.2f} m ({self.base_frame})')

        def transform(self, frame):
            if frame not in self.tf:
                tr = self.tf_buffer.lookup_transform(self.base_frame, frame, Time())  # static mount TF
                r, t = tr.transform.rotation, tr.transform.translation
                self.tf[frame] = (quat_to_matrix((r.x, r.y, r.z, r.w)), np.array([t.x, t.y, t.z]))
            return self.tf[frame]

        def on_cloud(self, m):
            try:
                rotation, translation = self.transform(m.header.frame_id)
            except Exception:                     # static TF not there yet: drop, never pass the body
                return
            fields = {f.name: f for f in m.fields}
            if any(k not in fields or fields[k].datatype != PointField.FLOAT32 for k in 'xyz') \
                    or m.is_bigendian or m.row_step != m.width * m.point_step:
                self.get_logger().error('unsupported cloud layout: passing it on unfiltered',
                                        throttle_duration_sec=30.0)
                self.pub.publish(m)
                return
            n = m.width * m.height
            data, kept = crop_points(m.data, n, m.point_step, [fields[k].offset for k in 'xyz'],
                                     rotation, translation, self.box)
            out = PointCloud2()
            out.header, out.fields, out.is_bigendian = m.header, m.fields, m.is_bigendian
            out.point_step, out.height, out.width = m.point_step, 1, kept
            out.row_step, out.is_dense = kept * m.point_step, m.is_dense
            out.data = data
            self.pub.publish(out)
            self.n_clouds += 1
            self.n_in += n
            self.n_out += kept

        def report(self):
            if not self.n_clouds:
                self.get_logger().warning('no clouds in the last 30 s (lidar running? TF base_link -> lidar?)')
                return
            removed = 1.0 - self.n_out / max(self.n_in, 1)
            msg = (f'{self.n_clouds} clouds, {self.n_in / self.n_clouds:.0f} points each, '
                   f'{removed:.0%} dropped as robot body')
            if removed > 0.5:
                self.get_logger().warning(msg + ': more than half, check the box and the lidar mount TF')
            else:
                self.get_logger().info(msg)
            self.n_clouds = self.n_in = self.n_out = 0

    rclpy.init()
    node = BodyFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
