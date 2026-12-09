#!/usr/bin/env python3
"""Wheel + gyro odometry for the P3-AT: owns the odom -> base_link TF instead of RKO-LIO (8 Dec).

Why. On 8 Dec (runs 00:32 and 00:38) RKO-LIO kept "driving" at 0.02-0.14 m/s for minutes while the
wheels said the robot stood still (wheel v = w = 0 exactly), and it reported forward motion while the
robot was only turning on the spot. SLAM put the robot 18 m away from where it was, Nav2 aborted its
goal after 30 recoveries, and the error kept growing after the robot stopped (LIO path 45.7 m, wheels
2.2 m in 9.7 min). The P3-AT's encoders do not have that failure: standing still is exactly zero.

How.
  * distance: wheel odometry (/odom from p2os, ~10 Hz): forward speed x dt, along the current heading.
    Skid steer slips sideways in turns, but forward distance from the encoders is good.
  * heading: the L2's built-in IMU gyro (/unilidar/imu, ~750 Hz), rotated into base_link with the
    static TF. Skid-steer wheel yaw is unreliable (wheels slip in every turn: 0.24 vs 0.17 rad/s
    measured on 8 Dec), the gyro is not.
    The rotation is taken from `gyro_frame` (odometry.launch.py: unilidar_lidar), not from the IMU
    message's frame. The IMU and the lidar share their axes inside the L2 (the factory IMU -> lidar
    transform is a translation only), and the lidar frame is the one that carries the upside-down flip
    (lidar.launch.py keeps unilidar_imu unflipped for RKO-LIO). With unilidar_imu the gyro's yaw rate
    came out with the wrong sign: on 8 Dec 15:28 the fused heading turned the opposite way to the
    lidar's own scan matching in every turn (correlation -0.98), Nav2's controller held turns at
    0.05-0.15 rad/s and the map heading was off by up to 180 deg. If the gyro and the wheels still
    disagree on the turning direction, report() warns.
  * standing still (zero-velocity update): when the wheels report no motion for `still_s`, the pose is
    held exactly and the gyro's offset (bias) is re-measured, so it does not turn a still robot.
    The L2 motor shakes the IMU (gyro noise ~0.1 rad/s), which averages out at 750 Hz.
  * no IMU (stale for `imu_timeout_s`): heading from the wheels' yaw rate x `wheel_yaw_scale`.
RTAB-Map then corrects the slow drift left in this odometry with lidar scan matching (map -> odom),
which is what it is built for (RGBD/NeighborLinkRefining in slam.launch.py).

RKO-LIO keeps running and publishing /rko_lio/odom for comparison (odometry.launch.py remaps its TF
away); odom_source:=lio in odometry.launch.py goes back to RKO-LIO owning the TF.

Publishes: TF odom -> base_link and /odometry/fused (nav_msgs/Odometry), at `rate_hz`.
"""
import math

# ---------------------------------------------------------------------------------------- core (no ROS)


class WheelGyroOdom:
    """2D odometry from wheel speed (distance) and gyro (heading), holding still when the wheels do."""

    def __init__(self, still_s=0.5, still_v=0.005, still_w=0.01, bias_tau_s=5.0, imu_timeout_s=0.2,
                 wheel_timeout_s=0.5, wheel_yaw_scale=1.0, max_gyro_rad_s=3.0):
        self.still_s = still_s            # wheels below still_v / still_w for this long: standing still
        self.still_v = still_v            # m/s
        self.still_w = still_w            # rad/s
        self.bias_tau_s = bias_tau_s      # time constant of the bias average while still
        self.imu_timeout_s = imu_timeout_s
        self.wheel_timeout_s = wheel_timeout_s
        self.wheel_yaw_scale = wheel_yaw_scale
        self.max_gyro = max_gyro_rad_s    # larger readings are glitches, ignored
        self.x = self.y = self.yaw = 0.0
        self.v = 0.0                      # latest wheel forward speed
        self.w = 0.0                      # latest yaw rate used (gyro - bias, or wheel)
        self.wheel_v = self.wheel_w = 0.0
        self.t_wheel = None               # time of the last wheel message
        self.t_moving = None              # last time the wheels reported motion
        self.t_imu = None
        self.t_pose = None                # time the pose was last advanced
        self.bias = 0.0
        self.bias_known = False
        self.n_bias = 0                   # still gyro samples averaged so far

    # ---- state ---------------------------------------------------------------------------------
    def still(self, t):
        """True while the wheels have reported no motion for still_s (and are not stale).
        Before the first wheel message the robot counts as still (8 Dec: the gyro alone turned the
        start pose 3 deg while p2os was still syncing): the pose is held and the bias learnt."""
        if self.t_wheel is None:
            return True
        if t - self.t_wheel > self.wheel_timeout_s:
            return False
        return self.t_moving is None or t - self.t_moving >= self.still_s

    def imu_ok(self, t):
        return self.t_imu is not None and t - self.t_imu <= self.imu_timeout_s

    # ---- inputs --------------------------------------------------------------------------------
    def wheel(self, t, v, w):
        """Wheel odometry twist: forward speed v (m/s), yaw rate w (rad/s), at time t (s)."""
        if abs(v) > self.still_v or abs(w) > self.still_w:
            self.t_moving = t
        self._advance(t)
        self.wheel_v, self.wheel_w = v, w
        self.t_wheel = t
        if not self.imu_ok(t):
            self.w = 0.0 if self.still(t) else w * self.wheel_yaw_scale
        self.v = 0.0 if self.still(t) else v

    def gyro(self, t, wz):
        """Yaw rate about base_link z (rad/s) from the IMU, at time t (s)."""
        if not math.isfinite(wz) or abs(wz) > self.max_gyro:
            return
        dt = 0.0 if self.t_imu is None else max(0.0, min(t - self.t_imu, 0.1))
        self.t_imu = t
        if self.still(t):
            # plain running mean at first (one noisy sample is ~0.1 rad/s off), then a slow average
            # over bias_tau_s, so the bias can follow temperature
            self.n_bias += 1
            a = 1.0 / self.n_bias
            if dt > 0.0:
                a = max(a, dt / (self.bias_tau_s + dt))
            self.bias += a * (wz - self.bias)
            self.bias_known = True
            self._advance(t)
            self.w = 0.0
            return
        self._advance(t)
        self.w = wz - self.bias

    # ---- integration ---------------------------------------------------------------------------
    def _advance(self, t):
        """Move the pose from t_pose to t with the current v and w (held still if standing)."""
        if self.t_pose is None:
            self.t_pose = t
            return
        dt = t - self.t_pose
        if dt <= 0.0:
            return
        dt = min(dt, 0.2)                 # a gap in the data: do not extrapolate far
        if self.still(t):
            self.v = self.w = 0.0
        else:
            # wheel speed goes stale: stop moving forward until the next wheel message
            if self.t_wheel is None or t - self.t_wheel > self.wheel_timeout_s:
                self.v = 0.0
            if not self.imu_ok(t) and (self.t_wheel is None or t - self.t_wheel > self.wheel_timeout_s):
                self.w = 0.0
        mid = self.yaw + 0.5 * self.w * dt
        self.x += self.v * dt * math.cos(mid)
        self.y += self.v * dt * math.sin(mid)
        self.yaw = math.atan2(math.sin(self.yaw + self.w * dt), math.cos(self.yaw + self.w * dt))
        self.t_pose = t

    def pose(self, t):
        """(x, y, yaw, v, w) advanced to time t."""
        self._advance(t)
        return self.x, self.y, self.yaw, self.v, self.w


def quat_rotate(q, v):
    """Rotate vector v by quaternion q = (x, y, z, w)."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx))


# ---------------------------------------------------------------------------------------- ROS node


def main():
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import Imu
    from tf2_ros import Buffer, TransformBroadcaster, TransformListener

    class OdomFusion(Node):
        def __init__(self):
            super().__init__('odom_fusion')
            p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
            self.odom_frame = p('odom_frame', 'odom')
            self.base_frame = p('base_frame', 'base_link')
            self.imu_frame = p('imu_frame', 'unilidar_imu')
            # frame whose orientation is the gyro's axes; '' = the IMU message's frame (see the top)
            self.gyro_frame = p('gyro_frame', '')
            self.core = WheelGyroOdom(
                still_s=p('still_s', 0.5), still_v=p('still_v', 0.005), still_w=p('still_w', 0.01),
                bias_tau_s=p('bias_tau_s', 5.0), imu_timeout_s=p('imu_timeout_s', 0.2),
                wheel_timeout_s=p('wheel_timeout_s', 0.5), wheel_yaw_scale=p('wheel_yaw_scale', 1.0))
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.imu_rot = None       # quaternion base_link <- imu frame
            self.tf_pub = TransformBroadcaster(self)
            self.odom_pub = self.create_publisher(Odometry, '/odometry/fused', 10)
            self.create_subscription(Odometry, p('wheel_topic', '/odom'), self.on_wheel, 20)
            self.create_subscription(Imu, p('imu_topic', '/unilidar/imu'), self.on_imu,
                                     qos_profile_sensor_data)
            self.create_timer(1.0 / p('rate_hz', 50.0), self.publish)
            self.create_timer(5.0, self.report)
            self.n_imu = self.n_wheel = 0
            self.n_turn_agree = self.n_turn_disagree = 0   # gyro vs wheels turning direction, per report
            self.get_logger().info('odom_fusion: wheels for distance, IMU gyro for heading, '
                                   'held still when the wheels are; publishing TF '
                                   f'{self.odom_frame} -> {self.base_frame}')

        def now_s(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_wheel(self, msg):
            self.n_wheel += 1
            t, w_wheel = self.now_s(), msg.twist.twist.angular.z
            # a clear turn on the wheels and on the gyro: do they agree on the direction?
            if abs(w_wheel) > 0.1 and self.core.imu_ok(t) and not self.core.still(t) and abs(self.core.w) > 0.05:
                if (w_wheel > 0) == (self.core.w > 0):
                    self.n_turn_agree += 1
                else:
                    self.n_turn_disagree += 1
            self.core.wheel(t, msg.twist.twist.linear.x, w_wheel)

        def on_imu(self, msg):
            if self.imu_rot is None:
                frame = self.gyro_frame or msg.header.frame_id or self.imu_frame
                try:
                    tr = self.tf_buffer.lookup_transform(self.base_frame, frame, Time())
                except Exception:  # static TF not there yet
                    return
                r = tr.transform.rotation
                self.imu_rot = (r.x, r.y, r.z, r.w)
                self.get_logger().info(f'gyro axes from frame {frame} (IMU messages in {msg.header.frame_id}) '
                                       f'-> {self.base_frame} rotation {tuple(round(c, 3) for c in self.imu_rot)}')
            av = msg.angular_velocity
            self.n_imu += 1
            self.core.gyro(self.now_s(), quat_rotate(self.imu_rot, (av.x, av.y, av.z))[2])

        def publish(self):
            if self.core.t_wheel is None:
                return    # nothing from the robot yet: no TF, so nobody uses a made-up pose
            x, y, yaw, v, w = self.core.pose(self.now_s())
            stamp = self.get_clock().now().to_msg()
            qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.odom_frame
            t.child_frame_id = self.base_frame
            t.transform.translation.x, t.transform.translation.y = x, y
            t.transform.rotation.z, t.transform.rotation.w = qz, qw
            self.tf_pub.sendTransform(t)
            o = Odometry()
            o.header.stamp = stamp
            o.header.frame_id = self.odom_frame
            o.child_frame_id = self.base_frame
            o.pose.pose.position.x, o.pose.pose.position.y = x, y
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
            o.twist.twist.linear.x, o.twist.twist.angular.z = v, w
            self.odom_pub.publish(o)

        def report(self):
            c, t = self.core, self.now_s()
            src = 'gyro' if c.imu_ok(t) else 'WHEELS (no IMU)'
            self.get_logger().info(
                f'pose ({c.x:+.2f}, {c.y:+.2f}) m, {math.degrees(c.yaw):+.1f} deg | heading from {src}, '
                f'gyro bias {c.bias:+.4f} rad/s | {"still" if c.still(t) else "moving"} | '
                f'msgs/5 s: wheel {self.n_wheel}, imu {self.n_imu}')
            if self.n_turn_disagree >= 5 and self.n_turn_disagree > 2 * self.n_turn_agree:
                self.get_logger().warning(
                    f'gyro and wheels turn in OPPOSITE directions ({self.n_turn_disagree} of '
                    f'{self.n_turn_agree + self.n_turn_disagree} turning samples): the heading is inverted. '
                    f'Check gyro_frame (now {self.gyro_frame or "the IMU frame"}) and the lidar mount TF')
            self.n_imu = self.n_wheel = 0
            self.n_turn_agree = self.n_turn_disagree = 0

    rclpy.init()
    node = OdomFusion()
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
