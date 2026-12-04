#!/usr/bin/env python3
"""Everything RKO-LIO gets from the lidar goes through here (/unilidar/cloud -> /rko_lio/cloud_in).
Two jobs: hold the clouds back until the IMU is steady, then pass on the last `stack` clouds stacked.

1. Start-up gate (3 Dec). RKO-LIO estimates gravity and the gyro bias ONCE, from the IMU samples
   that arrive before its first lidar cloud, and keeps them for the whole run. The L2's motor shakes
   the IMU (gyro y std ~0.11 rad/s) and right after the driver resets the L2 its IMU data is sparse or
   still settling: starts came out 79-81 deg from level, or with a 0.086 rad/s gyro bias (real ~0.005),
   which "turned" a still robot 120 deg. The gate opens once the last `hold_s` of IMU is:
     * flowing: >= min_rate_hz samples per second received,
     * gravity: mean |accel| within accel_tol of 9.81 and along the IMU's z within max_tilt_deg,
     * still:   mean gyro (the bias RKO-LIO is about to estimate) under max_gyro_rad_s.
   If the IMU never settles it opens anyway after max_wait_s (with a warning); run_demo.sh's start
   checks then decide.

2. Sliding window (4 Dec). Each cloud passed on is the newest cloud plus the `stack` - 1 before it,
   at the same rate (one out per cloud in). One L2 cloud (~0.25 s) is too thin for RKO-LIO's scan
   matching in a roomier room with the lidar upside down (about half the points are floor, which
   rotates with the L2's scan pattern): on a still robot its heading ran off 60-84 deg in 10 s.
   Replayed offline (RKO-LIO offline_node, same config) on two still recordings:
     3 Dec 23:30   1 cloud 4.2 deg / 0.14 m   2 stacked 1.0 deg / 0.02 m   3 stacked 0.9 deg / 0.01 m
     4 Dec 12:13   1 cloud 31 deg / 0.41 m    2 stacked 2 deg / 0.01 m     3 stacked 1 deg / 0.01 m
   Not yet checked while driving: RKO-LIO runs with deskew off, so a stacked cloud smears with the
   motion over its window (2 x 0.25 s: up to ~15 cm at 0.3 m/s). stack:=1 turns stacking off.
   The stacked cloud carries the newest cloud's header (stamp, frame); each older cloud's per-point
   `time` is shifted to stay relative to that stamp (negative), in case deskew is turned on later.
   Only RKO-LIO sees the stacked clouds: Nav2, RTAB-Map and Foxglove keep /unilidar/cloud as it is.
"""
import array
import collections
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2, PointField


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class CloudGate(Node):
    def __init__(self):
        super().__init__('cloud_gate')
        p = self.declare_parameter
        self.hold_s = p('hold_s', 3.0).value
        # L2 sends ~700-1000 Hz, but this Python callback only keeps up with part of it on a busy Jetson
        # (130-150 Hz received in a bag replay, 4 Dec). The check is "is the IMU flowing", so 50 is enough.
        self.min_rate = p('min_rate_hz', 50.0).value
        self.accel_tol = p('accel_tol', 0.5).value              # m/s2 around 9.81
        self.max_tilt = math.radians(p('max_tilt_deg', 15.0).value)
        self.max_gyro = p('max_gyro_rad_s', 0.03).value
        self.max_wait = p('max_wait_s', 30.0).value
        self.stack = max(1, int(p('stack', 2).value))           # clouds per output (1 = no stacking)
        self.max_age = p('stack_max_age_s', 0.8).value          # older clouds are never stacked (gaps)
        self.imu = collections.deque()                          # (monotonic t, ax, ay, az, gx, gy, gz)
        self.clouds = collections.deque()                       # (stamp s, PointCloud2), newest last
        self.open = False
        self.start = time.monotonic()
        self.next_report = self.start + 5.0
        self.first_out = True
        self.full_logged = self.stack == 1
        # Reliable out: matches RKO-LIO's subscription whether it asks for reliable or best effort.
        self.pub = self.create_publisher(PointCloud2, p('output', '/rko_lio/cloud_in').value,
                                         QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE))
        # Reliable in, as the driver publishes (check_lidar.py: best effort dropped the big clouds
        # when the Jetson was busy). Depth 2: only the newest matters.
        self.create_subscription(PointCloud2, p('input', '/unilidar/cloud').value, self.on_cloud,
                                 QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE))
        self.imu_sub = self.create_subscription(Imu, p('imu', '/unilidar/imu').value, self.on_imu,
                                                qos_profile_sensor_data)
        self.create_timer(0.25, self.check)
        self.get_logger().info(f'holding clouds back from RKO-LIO until {self.hold_s:.0f} s of steady IMU '
                               f'(keep the robot still); then {self.stack} cloud(s) stacked per output')

    # ------------------------------------------------------------------ start-up gate
    def on_imu(self, m):
        a, g = m.linear_acceleration, m.angular_velocity
        now = time.monotonic()
        self.imu.append((now, a.x, a.y, a.z, g.x, g.y, g.z))
        while self.imu and now - self.imu[0][0] > self.hold_s:
            self.imu.popleft()

    def why_not(self):
        """'' if the last hold_s of IMU is good, else what is wrong."""
        if not self.imu or time.monotonic() - self.start < self.hold_s:
            return 'collecting'
        d = np.array(self.imu)
        rate = len(d) / self.hold_s
        if rate < self.min_rate or time.monotonic() - d[-1, 0] > 0.1:
            return f'IMU sparse ({rate:.0f} Hz)'
        acc, gyro = d[:, 1:4].mean(axis=0), d[:, 4:7].mean(axis=0)
        norm = float(np.linalg.norm(acc))
        if abs(norm - 9.81) > self.accel_tol:
            return f'|accel| {norm:.2f} m/s2'
        tilt = math.acos(min(1.0, abs(acc[2]) / norm))
        if tilt > self.max_tilt:
            return f'gravity {math.degrees(tilt):.0f} deg off the IMU z axis'
        if np.linalg.norm(gyro) > self.max_gyro:
            return f'gyro mean {np.linalg.norm(gyro):.3f} rad/s (robot moving?)'
        return ''

    def check(self):
        if self.open:
            return
        why = self.why_not()
        waited = time.monotonic() - self.start
        if not why:
            d = np.array(self.imu)
            self.get_logger().info(
                f'IMU steady after {waited:.1f} s ({len(d) / self.hold_s:.0f} Hz, gyro mean '
                f'{np.linalg.norm(d[:, 4:7].mean(axis=0)):.4f} rad/s): passing clouds to RKO-LIO')
            self.open = True
        elif waited > self.max_wait:
            self.get_logger().warn(f'IMU still not steady after {waited:.0f} s ({why}): '
                                   'passing clouds anyway')
            self.open = True
        elif time.monotonic() > self.next_report:
            self.get_logger().info(f'waiting for a steady IMU: {why}')
            self.next_report += 5.0
        if self.open:
            self.destroy_subscription(self.imu_sub)   # no longer needed: only clouds from here on
            self.imu.clear()

    # ------------------------------------------------------------------ sliding window
    def on_cloud(self, m):
        now = stamp_s(m)
        last = self.clouds[-1][1] if self.clouds else None
        if last is not None and (last.point_step != m.point_step or last.fields != m.fields
                                 or last.header.frame_id != m.header.frame_id or now <= self.clouds[-1][0]):
            self.clouds.clear()                       # layout changed or time went back: start over
        self.clouds.append((now, m))
        while len(self.clouds) > self.stack or now - self.clouds[0][0] > self.max_age:
            self.clouds.popleft()
        if not self.open:
            return                                    # keep filling the window while held back
        out = m if len(self.clouds) == 1 else self.stacked(now, m)
        self.pub.publish(out)
        if self.first_out or (not self.full_logged and len(self.clouds) == self.stack):
            self.get_logger().info(f'{"first cloud" if self.first_out else "now"} to RKO-LIO: '
                                   f'{len(self.clouds)} of {self.stack} clouds stacked, {out.width * out.height} points')
            self.first_out = False
            self.full_logged = self.full_logged or len(self.clouds) == self.stack

    def stacked(self, now, newest):
        """The clouds in the window as one PointCloud2 with the newest cloud's header."""
        step = newest.point_step
        time_field = next((f for f in newest.fields if f.name == 'time' and f.datatype == PointField.FLOAT32
                           and f.count == 1), None)
        chunks = []
        for stamp, cloud in self.clouds:
            raw = np.frombuffer(cloud.data, dtype=np.uint8)
            if time_field is not None and stamp != now:
                pts = raw.reshape(-1, step).copy()
                o = time_field.offset
                t = pts[:, o:o + 4].copy().view(np.float32).ravel() + np.float32(stamp - now)
                pts[:, o:o + 4] = t.view(np.uint8).reshape(-1, 4)
                raw = pts.reshape(-1)
            chunks.append(raw)
        data = np.concatenate(chunks)
        out = PointCloud2()
        out.header = newest.header
        out.height, out.width = 1, len(data) // step
        out.fields, out.is_bigendian = newest.fields, newest.is_bigendian
        out.point_step, out.row_step = step, out.width * step
        out.is_dense = all(c.is_dense for _, c in self.clouds)
        out.data = array.array('B', data.tobytes())   # array.array: rclpy's fast path (no per-byte check)
        return out


def main():
    rclpy.init()
    node = CloudGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
