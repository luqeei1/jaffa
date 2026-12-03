#!/usr/bin/env bash
# Make the Unitree L2 ROS 2 driver start the lidar like Unitree's own example
# (unitree_lidar_sdk/examples/example_lidar_udp.cpp): start rotation, set work mode, reset.
# Upstream only sets the work mode. Our L2 then sent point packets with every range = 0
# (empty clouds, 2026-11-04), while the example, which also resets, got real points.
#
#   slam/src/p3at_real/scripts/patch_unilidar_driver.sh [path to unilidar_sdk2]   (default: slam/src/unilidar_sdk2)
#   (apply_patches.sh runs this for you)
#   then rebuild: colcon build --symlink-install --packages-select unitree_lidar_ros2
# Safe to run twice.
set -euo pipefail
sdk=${1:-$(readlink -f "$(dirname "$(readlink -f "$0")")/../..")/unilidar_sdk2}
f=$sdk/unitree_lidar_ros2/src/unitree_lidar_ros2/include/unitree_lidar_ros2.h
[[ -f $f ]] || { echo "not found: $f"; exit 1; }
# Patch 2 (2026-11-27): read every waiting packet on each 1 ms tick. Upstream parses ONE packet per
# tick (at most ~1000 a second), fewer than the L2 sends: with nothing else running the socket backlog
# grew 216 KB -> 5.3 MB in 24 s, so every scan reached SLAM seconds late, then packets were dropped,
# and RKO-LIO's pose ran away with the robot standing still.
drain_patch() {
  if grep -q 'handle_packet' "$f"; then echo "already patched (drain): $f"; return; fi
  python3 - "$f" <<'PY'
import sys
path = sys.argv[1]; s = open(path).read()
decl = "    void timer_callback();\n"
head = "void UnitreeLidarSDKNode::timer_callback()\n{\n    int result = lsdk_->runParse();\n"
if s.count(decl) != 1 or s.count(head) != 1:
    sys.exit("unexpected driver source, drain patch not applied: " + path)
s = s.replace(decl, decl + "    void handle_packet(int result);\n")
s = s.replace(head,
    "void UnitreeLidarSDKNode::timer_callback()\n{\n"
    "    // Drain everything already received (upstream parsed one packet per 1 ms tick: too slow for the L2).\n"
    "    for (int i = 0; i < 5000; ++i)\n    {\n"
    "        int result = lsdk_->runParse();\n"
    "        if (result == 0)\n            break;\n"
    "        handle_packet(result);\n    }\n}\n\n"
    "void UnitreeLidarSDKNode::handle_packet(int result)\n{\n")
open(path, "w").write(s)
print("patched (drain): " + path)
PY
}

if grep -q 'resetLidar' "$f"; then
  echo "already patched (start-up): $f"
  drain_patch
  exit 0
fi
grep -q '    lsdk_->setLidarWorkMode(work_mode_);' "$f" || { echo "unexpected driver source, not patched: $f"; exit 1; }
sed -i 's|^    lsdk_->setLidarWorkMode(work_mode_);|    // Same start-up as example_lidar_udp.cpp. Without the reset our L2 sent all-zero ranges.\
    lsdk_->startLidarRotation();\
    std::this_thread::sleep_for(std::chrono::seconds(1));\
    lsdk_->setLidarWorkMode(work_mode_);\
    std::this_thread::sleep_for(std::chrono::seconds(1));\
    lsdk_->resetLidar();\
    std::this_thread::sleep_for(std::chrono::seconds(1));|' "$f"
grep -q '#include <thread>' "$f" || sed -i '0,/#include/s|#include|#include <chrono>\n#include <thread>\n#include|' "$f"
echo "patched (start-up): $f"
grep -n -A7 'Same start-up' "$f"
drain_patch
