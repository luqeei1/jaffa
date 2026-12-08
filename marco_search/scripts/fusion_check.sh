#!/usr/bin/env bash
# Fusion check (8 Dec): do the camera, thermal camera and radar agree on where a person is?
# Starts the search demo's sensors + belief map on ROS domain 77 with a fake, still robot pose
# (identity map -> odom -> base_link). No robot driver, no Nav2, no goto_point: nothing can drive.
# Then fusion_check.py turns sensing on, collects, and prints each sensor's people in base_link.
#
#   marco_search/scripts/fusion_check.sh [seconds]      (default 20; logs in ~/marco_fusion_check/)
#
# Stand 1-3 m in front of the robot, a little to one side, moving slightly, while it collects.
# RADAR=0 / THERMAL=0 leave those out. Do not run it while run_demo.sh is running (same sensors).
set -u
SECONDS_TO_COLLECT=${1:-20}
OUT=${OUT:-$HOME/marco_fusion_check}
mkdir -p "$OUT"; rm -f "$OUT"/*.log
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
MARCO_WS=${MARCO_WS:-$HOME/marco_demo_ws}
set +u
source /opt/ros/humble/setup.bash
source "$REPO/slam/install/setup.bash"
source "$MARCO_WS/install/setup.bash"
set -u
export JAFFA_ROOT=$REPO PYTHONUNBUFFERED=1 ROS_DOMAIN_ID=77
RADAR=${RADAR:-1} THERMAL=${THERMAL:-1}

PIDS=()
bg() { local name=$1; shift; setsid "$@" > "$OUT/$name.log" 2>&1 & PIDS+=($!); }
cleanup() { for p in "${PIDS[@]}"; do kill -INT -- -"$p" 2>/dev/null; done; sleep 3
            for p in "${PIDS[@]}"; do kill -9 -- -"$p" 2>/dev/null; done; }
trap cleanup EXIT

bg tf_map  ros2 run tf2_ros static_transform_publisher --frame-id map --child-frame-id odom
bg tf_odom ros2 run tf2_ros static_transform_publisher --frame-id odom --child-frame-id base_link
# Same mounting defaults as run_demo.sh (search_demo.launch.py's own defaults).
bg demo ros2 launch marco_search search_demo.launch.py audio:=false goto:=false foxglove:=false face:=false \
    radar:=$([[ $RADAR == 1 ]] && echo true || echo false) thermal:=$([[ $THERMAL == 1 ]] && echo true || echo false)

echo "starting sensors (YOLO + RealSense take ~20-60 s) ... logs: $OUT"
for i in $(seq 120); do grep -q "RealSense ready" "$OUT/demo.log" && break; sleep 1; done
grep -q "RealSense ready" "$OUT/demo.log" && echo "camera ready after ${i}s" || { echo "CAMERA NOT READY (see $OUT/demo.log)"; }
if [[ $THERMAL == 1 ]]; then
    for i in $(seq 60); do grep -qiE "thermal_node.*(ready|started|running)" "$OUT/demo.log" && break; sleep 1; done
fi
sleep 5
python3 "$REPO/marco_search/scripts/fusion_check.py" --seconds "$SECONDS_TO_COLLECT"
echo
echo "belief map updates from this check:"
grep -E "\[belief_node\]: (Camera|CAMERA|THERMAL|RADAR|Thermal)" "$OUT/demo.log" | sed -E 's/^.*\[belief_node\]: /  /' | tail -8
