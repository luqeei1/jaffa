// Wheel + gyro odometry core for the P3-AT (no ROS): C++ port of WheelGyroOdom in scripts/odom_fusion.py.
//
// The Python node used ~58 % of a SLAM core (8 Dec 18:44), almost all of it taking 750 IMU messages a
// second through rclpy, and still dropped IMU messages. The logic is unchanged; see the top of
// scripts/odom_fusion.py for why it works the way it does. test/test_cpp_cores.cpp mirrors
// test/test_odom_fusion.py.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace p3at_real
{

struct WheelGyroOdomParams
{
  double still_s = 0.5;          // wheels below still_v / still_w for this long: standing still
  double still_v = 0.005;        // m/s
  double still_w = 0.01;         // rad/s
  double bias_tau_s = 5.0;       // time constant of the bias average while still
  double imu_timeout_s = 0.2;
  double wheel_timeout_s = 0.5;
  double wheel_yaw_scale = 1.0;
  double max_gyro_rad_s = 3.0;   // larger readings are glitches, ignored
};

/// 2D odometry from wheel speed (distance) and gyro (heading), holding still when the wheels do.
class WheelGyroOdom
{
public:
  explicit WheelGyroOdom(const WheelGyroOdomParams & p = {})
  : p_(p) {}

  // ---- state ------------------------------------------------------------------------------------
  /// True while the wheels have reported no motion for still_s (and are not stale). Before the first
  /// wheel message the robot counts as still: the pose is held and the bias learnt.
  bool still(double t) const
  {
    if (!t_wheel) {return true;}
    if (t - *t_wheel > p_.wheel_timeout_s) {return false;}
    return !t_moving || t - *t_moving >= p_.still_s;
  }

  bool imu_ok(double t) const {return t_imu && t - *t_imu <= p_.imu_timeout_s;}

  // ---- inputs -----------------------------------------------------------------------------------
  /// Wheel odometry twist: forward speed v (m/s), yaw rate w (rad/s), at time t (s).
  void wheel(double t, double v, double w)
  {
    if (std::abs(v) > p_.still_v || std::abs(w) > p_.still_w) {t_moving = t;}
    advance(t);
    wheel_v = v;
    wheel_w = w;
    t_wheel = t;
    if (!imu_ok(t)) {this->w = still(t) ? 0.0 : w * p_.wheel_yaw_scale;}
    this->v = still(t) ? 0.0 : v;
  }

  /// Yaw rate about base_link z (rad/s) from the IMU, at time t (s).
  void gyro(double t, double wz)
  {
    if (!std::isfinite(wz) || std::abs(wz) > p_.max_gyro_rad_s) {return;}
    const double dt = t_imu ? std::max(0.0, std::min(t - *t_imu, 0.1)) : 0.0;
    t_imu = t;
    if (still(t)) {
      // plain running mean at first, then a slow average over bias_tau_s (follows temperature)
      n_bias += 1;
      double a = 1.0 / n_bias;
      if (dt > 0.0) {a = std::max(a, dt / (p_.bias_tau_s + dt));}
      bias += a * (wz - bias);
      bias_known = true;
      advance(t);
      w = 0.0;
      return;
    }
    advance(t);
    w = wz - bias;
  }

  /// (x, y, yaw, v, w) advanced to time t.
  std::array<double, 5> pose(double t)
  {
    advance(t);
    return {x, y, yaw, v, w};
  }

  // public like the Python attributes: the node reports them
  double x = 0.0, y = 0.0, yaw = 0.0;
  double v = 0.0;                // latest wheel forward speed
  double w = 0.0;                // latest yaw rate used (gyro - bias, or wheel)
  double wheel_v = 0.0, wheel_w = 0.0;
  double bias = 0.0;
  bool bias_known = false;
  long n_bias = 0;               // still gyro samples averaged so far
  std::optional<double> t_wheel, t_moving, t_imu, t_pose;

private:
  /// Move the pose from t_pose to t with the current v and w (held still if standing).
  void advance(double t)
  {
    if (!t_pose) {
      t_pose = t;
      return;
    }
    double dt = t - *t_pose;
    if (dt <= 0.0) {return;}
    dt = std::min(dt, 0.2);      // a gap in the data: do not extrapolate far
    if (still(t)) {
      v = w = 0.0;
    } else {
      const bool wheels_stale = !t_wheel || t - *t_wheel > p_.wheel_timeout_s;
      if (wheels_stale) {v = 0.0;}
      if (!imu_ok(t) && wheels_stale) {w = 0.0;}
    }
    const double mid = yaw + 0.5 * w * dt;
    x += v * dt * std::cos(mid);
    y += v * dt * std::sin(mid);
    yaw = std::atan2(std::sin(yaw + w * dt), std::cos(yaw + w * dt));
    t_pose = t;
  }

  WheelGyroOdomParams p_;
};

/// Rotate vector v by quaternion q = (x, y, z, w).
inline std::array<double, 3> quat_rotate(const std::array<double, 4> & q, const std::array<double, 3> & v)
{
  const double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const double vx = v[0], vy = v[1], vz = v[2];
  const double tx = 2.0 * (qy * vz - qz * vy);
  const double ty = 2.0 * (qz * vx - qx * vz);
  const double tz = 2.0 * (qx * vy - qy * vx);
  return {vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx)};
}

}  // namespace p3at_real
