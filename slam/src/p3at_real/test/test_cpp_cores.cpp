// Tests for the C++ cores of odom_fusion and body_filter (include/p3at_real/*.hpp). They mirror
// test/test_odom_fusion.py and test/test_body_filter.py, so the C++ nodes keep the Python behaviour.
//
//   colcon test --packages-select p3at_real --ctest-args -R test_cpp_cores && colcon test-result --verbose

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "p3at_real/body_box.hpp"
#include "p3at_real/wheel_gyro_odom.hpp"

using p3at_real::WheelGyroOdom;
using p3at_real::WheelGyroOdomParams;

namespace
{

constexpr double WHEEL_DT = 0.1;          // p2os ~10 Hz
constexpr double IMU_DT = 1.0 / 750.0;    // L2 IMU

struct RunOpts
{
  double t0 = 0.0;
  double noise = 0.0;
  bool imu = true;
  bool wheels = true;
  unsigned seed = 1;
};

/// Feed `seconds` of constant wheel (v, w_wheel) and gyro (w_gyro + noise) data from t0.
double run(WheelGyroOdom & core, double seconds, double v, double w_wheel, double w_gyro, RunOpts o = {})
{
  std::mt19937 rnd(o.seed);
  std::normal_distribution<double> gauss(0.0, o.noise > 0.0 ? o.noise : 1.0);
  double t = o.t0, next_wheel = o.t0;
  const double end = o.t0 + seconds;
  while (t < end) {
    if (o.wheels && t >= next_wheel) {
      core.wheel(t, v, w_wheel);
      next_wheel += WHEEL_DT;
    }
    if (o.imu) {core.gyro(t, w_gyro + (o.noise > 0.0 ? gauss(rnd) : 0.0));}
    t += o.imu ? IMU_DT : WHEEL_DT / 10;
  }
  return end;
}

}  // namespace

TEST(WheelGyroOdom, StillRobotDoesNotMoveAndLearnsTheGyroBias)
{
  WheelGyroOdom core;
  const double end = run(core, 30.0, 0.0, 0.0, 0.01, {.noise = 0.1});  // biased, shaken gyro
  const auto p = core.pose(end);
  EXPECT_EQ(p[0], 0.0);
  EXPECT_EQ(p[1], 0.0);
  EXPECT_EQ(p[2], 0.0);
  EXPECT_NEAR(core.bias, 0.01, 0.003);
}

TEST(WheelGyroOdom, StraightDriveUsesWheelDistanceAndRemovesTheBias)
{
  WheelGyroOdom core;
  double t = run(core, 10.0, 0.0, 0.0, 0.01, {.noise = 0.1});            // learn the bias at rest
  t = run(core, 10.0, 0.3, 0.0, 0.01, {.t0 = t, .noise = 0.1});
  const auto p = core.pose(t);
  EXPECT_NEAR(p[0], 3.0, 0.05);
  EXPECT_LT(std::abs(p[1]), 0.05);
  EXPECT_LT(std::abs(p[2] * 180.0 / M_PI), 1.0);
}

TEST(WheelGyroOdom, TurnOnTheSpotTakesHeadingFromTheGyroNotTheSlippingWheels)
{
  WheelGyroOdom core;
  double t = run(core, 5.0, 0.0, 0.0, 0.0);
  t = run(core, 5.0, 0.0, 0.24, 0.17, {.t0 = t});                        // wheels over-report (8 Dec)
  const auto p = core.pose(t);
  EXPECT_NEAR(p[2], 0.85, 0.02);
  EXPECT_LT(std::hypot(p[0], p[1]), 1e-9);                               // no forward motion invented
}

TEST(WheelGyroOdom, WithoutImuHeadingComesFromTheWheels)
{
  WheelGyroOdomParams prm;
  prm.wheel_yaw_scale = 0.7;
  WheelGyroOdom core(prm);
  double t = run(core, 2.0, 0.0, 0.0, 0.0, {.imu = false});
  t = run(core, 5.0, 0.0, 0.2, 0.0, {.t0 = t, .imu = false});
  EXPECT_NEAR(core.pose(t)[2], 0.7 * 0.2 * 5.0, 0.05);
}

TEST(WheelGyroOdom, StaleWheelsStopForwardMotion)
{
  WheelGyroOdom core;
  double t = run(core, 2.0, 0.0, 0.0, 0.0);
  t = run(core, 2.0, 0.3, 0.0, 0.0, {.t0 = t});
  const double x_before = core.pose(t)[0];
  t = run(core, 3.0, 0.3, 0.0, 0.0, {.t0 = t, .wheels = false});        // p2os goes quiet
  EXPECT_LT(core.pose(t)[0] - x_before, 0.3 * 0.6);                      // at most wheel_timeout_s of travel
}

TEST(WheelGyroOdom, NoPoseChangeInTheFirstStillPeriodEvenWithABigBias)
{
  WheelGyroOdom core;
  run(core, 3.0, 0.0, 0.0, 0.086);                                       // the bad 3 Dec RKO-LIO start
  const auto p = core.pose(3.0);
  EXPECT_EQ(p[0], 0.0);
  EXPECT_EQ(p[1], 0.0);
  EXPECT_EQ(p[2], 0.0);
}

TEST(WheelGyroOdom, GyroBeforeTheFirstWheelMessageDoesNotTurnTheRobot)
{
  WheelGyroOdom core;
  double t = run(core, 60.0, 0.0, 0.0, 0.02, {.noise = 0.1, .wheels = false});  // p2os syncing
  const auto p = core.pose(t);
  EXPECT_EQ(p[0], 0.0);
  EXPECT_EQ(p[1], 0.0);
  EXPECT_EQ(p[2], 0.0);
  EXPECT_NEAR(core.bias, 0.02, 0.003);                                   // ... and the bias is learnt
  t = run(core, 5.0, 0.0, 0.2, 0.22, {.t0 = t});                         // then a real turn
  EXPECT_NEAR(core.pose(t)[2], 1.0, 0.03);
}

TEST(WheelGyroOdom, GlitchesAreIgnored)
{
  WheelGyroOdom core;
  core.gyro(0.0, NAN);
  core.gyro(0.0, 5.0);                                                   // above max_gyro_rad_s
  EXPECT_FALSE(core.t_imu.has_value());
}

namespace
{
std::array<double, 4> quat_mul(const std::array<double, 4> & a, const std::array<double, 4> & b)
{
  const double ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const double bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return {aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz};
}
// static TFs recorded on 8 Dec 15:28 (lidar.launch.py, lidar_upside_down:=true)
const std::array<double, 4> BASE_TO_IMU{0.014847, -0.017647, 0.000262, 0.999734};  // mount only, no flip
const std::array<double, 4> IMU_TO_LIDAR{1.0, 0.0, 0.0, 0.0};                       // the upside-down flip
}  // namespace

TEST(QuatRotate, UpsideDown)
{
  const auto r = p3at_real::quat_rotate({1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
  EXPECT_NEAR(r[0], 0.0, 1e-12);
  EXPECT_NEAR(r[1], 0.0, 1e-12);
  EXPECT_NEAR(r[2], -1.0, 1e-12);
}

TEST(QuatRotate, UpsideDownGyroYawHasTheRightSignInTheLidarFrame)
{
  const double w = 0.3;
  const std::array<double, 3> raw{0.0, 0.0, -w};
  EXPECT_NEAR(p3at_real::quat_rotate(quat_mul(BASE_TO_IMU, IMU_TO_LIDAR), raw)[2], w, 0.01);
  EXPECT_NEAR(p3at_real::quat_rotate(BASE_TO_IMU, raw)[2], -w, 0.01);   // the inverted 8 Dec lookup
}

// ---- body filter ---------------------------------------------------------------------------------

namespace
{
using p3at_real::Mat3;
using p3at_real::Vec3;

Mat3 matmul(const Mat3 & a, const Mat3 & b)
{
  Mat3 c{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {c[i][j] += a[i][k] * b[k][j];}
    }
  }
  return c;
}

Vec3 matvec(const Mat3 & a, const Vec3 & v)
{
  return {a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2], a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
    a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2]};
}

// base_link <- unilidar_lidar on 8 Dec: mount rotation, then the mount offset and the upside-down flip
const Mat3 R_BASE_IMU = p3at_real::quat_to_matrix(BASE_TO_IMU);
const Mat3 R_LIDAR = matmul(R_BASE_IMU, p3at_real::quat_to_matrix(IMU_TO_LIDAR));
const Vec3 T_LIDAR = matvec(R_BASE_IMU, {0.247878, -0.040947, 1.142182});

/// base_link point -> the dome-down lidar's frame: R^T (p - T)
Vec3 to_lidar(const Vec3 & p)
{
  const Vec3 d{p[0] - T_LIDAR[0], p[1] - T_LIDAR[1], p[2] - T_LIDAR[2]};
  return {R_LIDAR[0][0] * d[0] + R_LIDAR[1][0] * d[1] + R_LIDAR[2][0] * d[2],
    R_LIDAR[0][1] * d[0] + R_LIDAR[1][1] * d[1] + R_LIDAR[2][1] * d[2],
    R_LIDAR[0][2] * d[0] + R_LIDAR[1][2] * d[1] + R_LIDAR[2][2] * d[2]};
}

constexpr size_t STEP = 20;  // float32 x, y, z at 0, 4, 8, a float32 `time` at 12, 4 spare bytes

std::vector<uint8_t> make_cloud(const std::vector<Vec3> & pts)
{
  std::vector<uint8_t> data(pts.size() * STEP, 0);
  for (size_t i = 0; i < pts.size(); ++i) {
    const float f[4] = {static_cast<float>(pts[i][0]), static_cast<float>(pts[i][1]),
      static_cast<float>(pts[i][2]), static_cast<float>(i)};
    std::memcpy(data.data() + i * STEP, f, sizeof(f));
  }
  return data;
}

float field(const std::vector<uint8_t> & data, size_t i, size_t off)
{
  float f;
  std::memcpy(&f, data.data() + i * STEP + off, sizeof(f));
  return f;
}
}  // namespace

TEST(BodyFilter, BodyPointsGoAndTheRoomStays)
{
  const std::vector<Vec3> body{{0.0, 0.0, 0.6}, {0.1, 0.5, 0.4}, {-0.3, -0.2, 0.05}};
  const std::vector<Vec3> room{{2.0, 0.0, 0.3}, {0.0, -0.8, 0.3}, {0.2, 0.0, -0.11}, {0.0, 0.0, 1.6}};
  std::vector<Vec3> pts;
  for (const auto & p : body) {pts.push_back(to_lidar(p));}
  for (const auto & p : room) {pts.push_back(to_lidar(p));}
  const auto cloud = make_cloud(pts);
  std::vector<uint8_t> out;
  const size_t kept = p3at_real::crop_points(
    cloud.data(), pts.size(), STEP, {0, 4, 8}, R_LIDAR, T_LIDAR, p3at_real::DEFAULT_BODY_BOX, out);
  ASSERT_EQ(kept, room.size());
  ASSERT_EQ(out.size(), room.size() * STEP);
  for (size_t i = 0; i < room.size(); ++i) {
    const Vec3 expect = to_lidar(room[i]);
    for (size_t k = 0; k < 3; ++k) {EXPECT_NEAR(field(out, i, 4 * k), expect[k], 1e-5);}
    EXPECT_EQ(field(out, i, 12), static_cast<float>(body.size() + i));  // per-point time travels along
  }
}

TEST(BodyFilter, NanPointsAreKeptAndAnEmptyCloudIsFine)
{
  const std::vector<Vec3> pts{{NAN, NAN, NAN}, to_lidar({0.0, 0.0, 0.6})};
  const auto cloud = make_cloud(pts);
  std::vector<uint8_t> out;
  EXPECT_EQ(p3at_real::crop_points(cloud.data(), 2, STEP, {0, 4, 8}, R_LIDAR, T_LIDAR,
    p3at_real::DEFAULT_BODY_BOX, out), 1u);
  EXPECT_TRUE(std::isnan(field(out, 0, 0)));
  EXPECT_EQ(p3at_real::crop_points(nullptr, 0, STEP, {0, 4, 8}, R_LIDAR, T_LIDAR,
    p3at_real::DEFAULT_BODY_BOX, out), 0u);
  EXPECT_TRUE(out.empty());
}

TEST(BodyFilter, BoxEdgesFollowTheParameters)
{
  const p3at_real::Box box{-1.0, 1.0, -1.0, 1.0, 0.0, 1.0};
  const Mat3 eye{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  EXPECT_FALSE(p3at_real::outside_box({0.5, 0.5, 0.5}, eye, {0, 0, 0}, box));
  EXPECT_TRUE(p3at_real::outside_box({1.5, 0.0, 0.5}, eye, {0, 0, 0}, box));
}
