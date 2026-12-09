cmake_minimum_required(VERSION 3.8)
project(p3at_real)
# The workspace is built without a build type (slam/cmake: plain `colcon build`): optimise anyway, the C++
# nodes handle the 750 Hz IMU and every lidar cloud.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# C++ ports of scripts/odom_fusion.py and scripts/body_filter.py (9 Dec: together ~110 % of the SLAM cores
# in Python). The .py versions stay installed as a fallback (launch python_nodes:=true).
foreach(node odom_fusion body_filter)
  add_executable(${node} src/${node}.cpp)
  target_compile_features(${node} PRIVATE cxx_std_17)
  target_compile_options(${node} PRIVATE -Wall -Wextra)
  target_include_directories(${node} PRIVATE include)
  ament_target_dependencies(${node} rclcpp geometry_msgs nav_msgs sensor_msgs tf2 tf2_ros)
endforeach()
install(TARGETS odom_fusion body_filter DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/wasd_teleop.py scripts/drive_check.py scripts/wheel_test.py
  scripts/remote_teleop.py scripts/voice_teleop.py scripts/teleop_receiver.py scripts/cmd_vel_mux.py scripts/run_logger.py
  scripts/run_odometry.sh scripts/odom_compare.py scripts/run_slam.sh scripts/export_slam.sh
  scripts/check_lidar.py scripts/l2_packet_dump.py scripts/patch_unilidar_driver.sh
  scripts/wait_for_data.py scripts/cloud_gate.py scripts/check_lidar_network.sh scripts/apply_patches.sh scripts/stop_all.sh scripts/plot_run.py scripts/goto_point.py scripts/odom_fusion.py scripts/body_filter.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_cpp_cores test/test_cpp_cores.cpp)
  target_compile_features(test_cpp_cores PRIVATE cxx_std_20)   # designated initialisers in the test helpers
  target_include_directories(test_cpp_cores PRIVATE include)
endif()
ament_package()
