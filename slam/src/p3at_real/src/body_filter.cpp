// Drop the robot's own body from the lidar cloud before SLAM (/unilidar/cloud -> /unilidar/cloud/no_body).
// C++ port of scripts/body_filter.py (same parameters, topics and log lines); the Python version stays
// as a fallback (slam.launch.py python_nodes:=true). Why and how: see the top of scripts/body_filter.py.

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "p3at_real/body_box.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/point_field.hpp"
#include "tf2/exceptions.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

namespace p3at_real
{

class BodyFilter : public rclcpp::Node
{
public:
  BodyFilter()
  : Node("body_filter")
  {
    base_frame_ = declare_parameter("base_frame", "base_link");
    const char * names[6] = {"min_x", "max_x", "min_y", "max_y", "min_z", "max_z"};
    for (int i = 0; i < 6; ++i) {box_[i] = declare_parameter(names[i], DEFAULT_BODY_BOX[i]);}
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    pub_ = create_publisher<PointCloud2>(declare_parameter("output", "/unilidar/cloud/no_body"), 5);
    sub_ = create_subscription<PointCloud2>(
      declare_parameter("input", "/unilidar/cloud"), rclcpp::SensorDataQoS(),
      [this](PointCloud2::UniquePtr m) {on_cloud(std::move(m));});
    report_timer_ = rclcpp::create_timer(
      this, get_clock(), rclcpp::Duration::from_seconds(30.0), [this] {report();});
    RCLCPP_INFO(
      get_logger(), "body_filter: dropping points inside x %+.2f..%+.2f, y %+.2f..%+.2f, z %+.2f..%+.2f m (%s)",
      box_[0], box_[1], box_[2], box_[3], box_[4], box_[5], base_frame_.c_str());
  }

private:
  /// base_link <- frame (static mount TF, looked up once per frame and cached). Throws if not there yet.
  const std::pair<Mat3, Vec3> & transform(const std::string & frame)
  {
    auto it = tf_.find(frame);
    if (it == tf_.end()) {
      const auto tr = tf_buffer_->lookupTransform(base_frame_, frame, tf2::TimePointZero);
      const auto & r = tr.transform.rotation;
      const auto & t = tr.transform.translation;
      it = tf_.emplace(frame, std::make_pair(quat_to_matrix({r.x, r.y, r.z, r.w}), Vec3{t.x, t.y, t.z}))
        .first;
    }
    return it->second;
  }

  void on_cloud(PointCloud2::UniquePtr m)
  {
    const std::pair<Mat3, Vec3> * tr;
    try {
      tr = &transform(m->header.frame_id);
    } catch (const tf2::TransformException &) {
      return;  // static TF not there yet: drop, never pass the body
    }
    std::array<size_t, 3> offsets{};
    bool ok = !m->is_bigendian && m->row_step == m->width * m->point_step;
    const char * xyz[3] = {"x", "y", "z"};
    for (int k = 0; k < 3 && ok; ++k) {
      bool found = false;
      for (const auto & f : m->fields) {
        if (f.name == xyz[k]) {
          found = f.datatype == PointField::FLOAT32 && f.offset + 4 <= m->point_step;
          offsets[k] = f.offset;
          break;
        }
      }
      ok = found;
    }
    const size_t n = static_cast<size_t>(m->width) * m->height;
    if (!ok || m->data.size() < n * m->point_step) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 30000, "unsupported cloud layout: passing it on unfiltered");
      pub_->publish(std::move(m));
      return;
    }
    auto out = std::make_unique<PointCloud2>();
    const size_t kept = crop_points(
      m->data.data(), n, m->point_step, offsets, tr->first, tr->second, box_, out->data);
    out->header = m->header;
    out->fields = m->fields;
    out->is_bigendian = m->is_bigendian;
    out->point_step = m->point_step;
    out->height = 1;
    out->width = static_cast<uint32_t>(kept);
    out->row_step = static_cast<uint32_t>(kept * m->point_step);
    out->is_dense = m->is_dense;
    pub_->publish(std::move(out));
    ++n_clouds_;
    n_in_ += n;
    n_out_ += kept;
  }

  void report()
  {
    if (!n_clouds_) {
      RCLCPP_WARN(get_logger(), "no clouds in the last 30 s (lidar running? TF base_link -> lidar?)");
      return;
    }
    const double removed = 1.0 - static_cast<double>(n_out_) / std::max<size_t>(n_in_, 1);
    const int pct = static_cast<int>(std::lround(removed * 100.0));
    if (removed > 0.5) {
      RCLCPP_WARN(
        get_logger(), "%zu clouds, %.0f points each, %d%% dropped as robot body: more than half, check the "
        "box and the lidar mount TF", n_clouds_, static_cast<double>(n_in_) / n_clouds_, pct);
    } else {
      RCLCPP_INFO(
        get_logger(), "%zu clouds, %.0f points each, %d%% dropped as robot body", n_clouds_,
        static_cast<double>(n_in_) / n_clouds_, pct);
    }
    n_clouds_ = n_in_ = n_out_ = 0;
  }

  std::string base_frame_;
  Box box_{};
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::map<std::string, std::pair<Mat3, Vec3>> tf_;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr sub_;
  rclcpp::TimerBase::SharedPtr report_timer_;
  size_t n_clouds_ = 0, n_in_ = 0, n_out_ = 0;
};

}  // namespace p3at_real

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<p3at_real::BodyFilter>());
  rclcpp::shutdown();
  return 0;
}
