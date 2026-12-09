// Robot-body crop for lidar clouds (no ROS): C++ port of the core of scripts/body_filter.py.
//
// The Python node used ~51 % of a SLAM core (8 Dec 18:44). See the top of scripts/body_filter.py for
// why the body is removed and how the box was chosen. test/test_cpp_cores.cpp mirrors
// test/test_body_filter.py.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace p3at_real
{

using Mat3 = std::array<std::array<double, 3>, 3>;
using Vec3 = std::array<double, 3>;
/// min_x, max_x, min_y, max_y, min_z, max_z (base_link, metres)
using Box = std::array<double, 6>;

inline constexpr Box DEFAULT_BODY_BOX{-0.40, 0.40, -0.32, 0.62, -0.06, 1.30};

/// 3x3 rotation matrix of quaternion q = (x, y, z, w).
inline Mat3 quat_to_matrix(const std::array<double, 4> & q)
{
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  return {{{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
    {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
    {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}}};
}

/// True if point p (cloud frame) lies outside the box once moved into base_link with
/// rotation, translation (base_link <- cloud frame). NaN points count as outside (kept).
inline bool outside_box(const Vec3 & p, const Mat3 & r, const Vec3 & t, const Box & box)
{
  const double bx = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0];
  const double by = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1];
  const double bz = r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2];
  const bool inside = bx >= box[0] && bx <= box[1] && by >= box[2] && by <= box[3] &&
    bz >= box[4] && bz <= box[5];
  return !inside;
}

/// Copy the points of a raw PointCloud2 buffer that are outside the box into `out` (whole points, so
/// every field survives). Points are point_step-byte rows with little-endian float32 x, y, z at
/// xyz_offsets. Returns the number kept.
inline size_t crop_points(
  const uint8_t * data, size_t n_points, size_t point_step, const std::array<size_t, 3> & xyz_offsets,
  const Mat3 & rotation, const Vec3 & translation, const Box & box, std::vector<uint8_t> & out)
{
  out.resize(n_points * point_step);
  size_t kept = 0;
  for (size_t i = 0; i < n_points; ++i) {
    const uint8_t * row = data + i * point_step;
    float f[3];
    for (int k = 0; k < 3; ++k) {std::memcpy(&f[k], row + xyz_offsets[k], sizeof(float));}
    if (outside_box({f[0], f[1], f[2]}, rotation, translation, box)) {
      std::memcpy(out.data() + kept * point_step, row, point_step);
      ++kept;
    }
  }
  out.resize(kept * point_step);
  return kept;
}

}  // namespace p3at_real
