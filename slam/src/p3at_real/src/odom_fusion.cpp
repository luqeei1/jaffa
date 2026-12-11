// Wheel + gyro odometry node: owns odom -> base_link. C++ port of scripts/odom_fusion.py (same
// parameters, topics and log lines); the Python version stays as a fallback (odometry.launch.py
// python_nodes:=true). How and why: see the top of scripts/odom_fusion.py.
//
// Publishes: TF odom -> base_link and /odometry/fused (nav_msgs/Odometry), at rate_hz.

#include <cmath>
#include <memory>
#include <optional>
#include <string>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "p3at_real/wheel_gyro_odom.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "tf2/exceptions.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"


namespace p3at_real
{

class OdomFusion : public rclcpp::Node
{
public:
  OdomFusion()
  : Node("odom_fusion")
  {
    odom_frame_ = declare_parameter("odom_frame", "odom");
    base_frame_ = declare_parameter("base_frame", "base_link");
    imu_frame_ = declare_parameter("imu_frame", "unilidar_imu");
    // frame whose orientation is the gyro's axes; '' = the IMU message's frame (see odom_fusion.py)
    gyro_frame_ = declare_parameter("gyro_frame", "");
    WheelGyroOdomParams p;
    p.still_s = declare_parameter("still_s", 0.5);
    p.still_v = declare_parameter("still_v", 0.005);
    p.still_w = declare_parameter("still_w", 0.01);
    p.bias_tau_s = declare_parameter("bias_tau_s", 5.0);
    p.imu_timeout_s = declare_parameter("imu_timeout_s", 0.2);
    p.wheel_timeout_s = declare_parameter("wheel_timeout_s", 0.5);
    p.wheel_yaw_scale = declare_parameter("wheel_yaw_scale", 1.0);
    core_ = WheelGyroOdom(p);

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_pub_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/odometry/fused", 10);
    wheel_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      declare_parameter("wheel_topic", "/odom"), 20,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {on_wheel(*m);});
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      declare_parameter("imu_topic", "/unilidar/imu"), rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr m) {on_imu(*m);});
    const double rate_hz = declare_parameter("rate_hz", 50.0);
    // node clock, like rclpy's create_timer: follows use_sim_time for bag replays
    publish_timer_ = rclcpp::create_timer(
      this, get_clock(), rclcpp::Duration::from_seconds(1.0 / rate_hz), [this] {publish();});
    report_timer_ = rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(5.0), [this] {report();});
    RCLCPP_INFO(
      get_logger(), "odom_fusion: wheels for distance, IMU gyro for heading, held still when the "
      "wheels are; publishing TF %s -> %s", odom_frame_.c_str(), base_frame_.c_str());
  }

private:
  double now_s() {return now().seconds();}

  void on_wheel(const nav_msgs::msg::Odometry & msg)
  {
    ++n_wheel_;
    const double t = now_s(), w_wheel = msg.twist.twist.angular.z;
    // a clear turn on the wheels and on the gyro: do they agree on the direction?
    if (std::abs(w_wheel) > 0.1 && core_.imu_ok(t) && !core_.still(t) && std::abs(core_.w) > 0.05) {
      if ((w_wheel > 0) == (core_.w > 0)) {
        ++n_turn_agree_;
      } else {
        ++n_turn_disagree_;
      }
    }
    core_.wheel(t, msg.twist.twist.linear.x, w_wheel);
  }

  void on_imu(const sensor_msgs::msg::Imu & msg)
  {
    if (!imu_rot_) {
      const std::string frame = !gyro_frame_.empty() ? gyro_frame_ :
        (!msg.header.frame_id.empty() ? msg.header.frame_id : imu_frame_);
      geometry_msgs::msg::TransformStamped tr;
      try {
        tr = tf_buffer_->lookupTransform(base_frame_, frame, tf2::TimePointZero);
      } catch (const tf2::TransformException &) {
        return;  // static TF not there yet
      }
      const auto & r = tr.transform.rotation;
      imu_rot_ = std::array<double, 4>{r.x, r.y, r.z, r.w};
      RCLCPP_INFO(
        get_logger(), "gyro axes from frame %s (IMU messages in %s) -> %s rotation (%.3f, %.3f, %.3f, %.3f)",
        frame.c_str(), msg.header.frame_id.c_str(), base_frame_.c_str(), r.x, r.y, r.z, r.w);
      // The rotation is static and cached: stop receiving every /tf message from here on.
      tf_listener_.reset();
    }
    const auto & av = msg.angular_velocity;
    ++n_imu_;
    core_.gyro(now_s(), quat_rotate(*imu_rot_, {av.x, av.y, av.z})[2]);
  }

  void publish()
  {
    if (!core_.t_wheel) {
      return;  // nothing from the robot yet: no TF, so nobody uses a made-up pose
    }
    const auto [x, y, yaw, v, w] = core_.pose(now_s());
    const auto stamp = now();
    const double qz = std::sin(yaw / 2.0), qw = std::cos(yaw / 2.0);
    geometry_msgs::msg::TransformStamped t;
    t.header.stamp = stamp;
    t.header.frame_id = odom_frame_;
    t.child_frame_id = base_frame_;
    t.transform.translation.x = x;
    t.transform.translation.y = y;
    t.transform.rotation.z = qz;
    t.transform.rotation.w = qw;
    tf_pub_->sendTransform(t);
    nav_msgs::msg::Odometry o;
    o.header.stamp = stamp;
    o.header.frame_id = odom_frame_;
    o.child_frame_id = base_frame_;
    o.pose.pose.position.x = x;
    o.pose.pose.position.y = y;
    o.pose.pose.orientation.z = qz;
    o.pose.pose.orientation.w = qw;
    o.twist.twist.linear.x = v;
    o.twist.twist.angular.z = w;
    odom_pub_->publish(o);
  }

  void report()
  {
    const double t = now_s();
    RCLCPP_INFO(
      get_logger(), "pose (%+.2f, %+.2f) m, %+.1f deg | heading from %s, gyro bias %+.4f rad/s | %s | "
      "msgs/5 s: wheel %ld, imu %ld", core_.x, core_.y, core_.yaw * 180.0 / M_PI,
      core_.imu_ok(t) ? "gyro" : "WHEELS (no IMU)", core_.bias, core_.still(t) ? "still" : "moving",
      n_wheel_, n_imu_);
    if (n_turn_disagree_ >= 5 && n_turn_disagree_ > 2 * n_turn_agree_) {
      RCLCPP_WARN(
        get_logger(), "gyro and wheels turn in OPPOSITE directions (%ld of %ld turning samples): the "
        "heading is inverted. Check gyro_frame (now %s) and the lidar mount TF", n_turn_disagree_,
        n_turn_agree_ + n_turn_disagree_, gyro_frame_.empty() ? "the IMU frame" : gyro_frame_.c_str());
    }
    n_imu_ = n_wheel_ = 0;
    n_turn_agree_ = n_turn_disagree_ = 0;
  }

  std::string odom_frame_, base_frame_, imu_frame_, gyro_frame_;
  WheelGyroOdom core_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::optional<std::array<double, 4>> imu_rot_;   // quaternion base_link <- gyro frame
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheel_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::TimerBase::SharedPtr publish_timer_, report_timer_;
  long n_imu_ = 0, n_wheel_ = 0, n_turn_agree_ = 0, n_turn_disagree_ = 0;
};

}  // namespace p3at_real

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<p3at_real::OdomFusion>());
  rclcpp::shutdown();
  return 0;
}
