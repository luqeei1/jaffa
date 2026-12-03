#!/usr/bin/env bash
# Bench test: real RealSense + real ReSpeaker -> person_node / audio_node -> belief_node.
# SLAM is faked by an identity map->odom->base_link TF. No robot driver, no Nav2, no goals.
# Runs on ROS domain 77 so it cannot talk to anything else. Usage: marco_search/scripts/bench_sensors.sh [log dir]
set -u
OUT=${1:-$HOME/marco_bench_logs}
mkdir -p "$OUT"; rm -f "$OUT"/*.log
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
set +u
source /opt/ros/humble/setup.bash
source "$REPO/slam/install/setup.bash"
source /home/jaffa/marco_demo_ws/install/setup.bash
set -u
export JAFFA_ROOT=$REPO PYTHONUNBUFFERED=1
# REAL_SLAM=1: use the running SLAM (run_slam.sh) for map -> base_link instead of a fake one,
# on the normal ROS domain. Still no Nav2, goto_point or search_manager: nothing can drive.
REAL_SLAM=${REAL_SLAM:-0}
[[ $REAL_SLAM == 1 ]] || export ROS_DOMAIN_ID=77
PARAMS=/home/jaffa/marco_demo_ws/install/marco_search/share/marco_search/config/search_demo.yaml
PIDS=()
bg() { local name=$1; shift; setsid "$@" > "$OUT/$name.log" 2>&1 & PIDS+=($!); }
cleanup() { for p in "${PIDS[@]}"; do kill -INT -- -"$p" 2>/dev/null; done; sleep 3
            for p in "${PIDS[@]}"; do kill -9 -- -"$p" 2>/dev/null; done; }
trap cleanup EXIT

[[ $REAL_SLAM == 1 ]] || bg tf_map  ros2 run tf2_ros static_transform_publisher --frame-id map --child-frame-id odom
[[ $REAL_SLAM == 1 ]] || bg tf_odom ros2 run tf2_ros static_transform_publisher --frame-id odom --child-frame-id base_link
bg tf_cam  ros2 run tf2_ros static_transform_publisher --x 0.20 --z 0.45 --frame-id base_link --child-frame-id camera_link
bg tf_opt  ros2 run tf2_ros static_transform_publisher --qx -0.5 --qy 0.5 --qz -0.5 --qw 0.5 \
           --frame-id camera_link --child-frame-id camera_color_optical_frame
bg audio   ros2 launch marco_audio marco_audio.launch.py mic_x:=0.15 mic_z:=0.25 trigger_db:=10
bg person  ros2 run --prefix "$REPO/rgbd/.venv/bin/python" marco_search person_node --ros-args \
           -r __node:=person_node --params-file "$PARAMS" -p device:=0
bg belief  ros2 run marco_search belief_node --ros-args -r __node:=belief_node --params-file "$PARAMS"
bg events  ros2 topic echo /marco/audio/sound_event
bg dets    ros2 topic echo /marco/person/detections --no-arr

echo "waiting for YOLO + RealSense + Vosk to load..."
for i in $(seq 90); do grep -q "RealSense ready" "$OUT/person.log" && break; sleep 1; done
grep -q "RealSense ready" "$OUT/person.log" && echo "camera ready after ${i}s" || echo "CAMERA NOT READY"
sleep 5
PUB="python3 $(dirname "$(readlink -f "$0")")/set_sensing.py"

echo
echo "SENSE window 1: stand 1-2 m in front of the camera, a little to one side."
read -rp "Press Enter when you are in place ... " _
$PUB true
for n in 3 2 1; do printf '  %s...' "$n"; sleep 1; done
printf '\n\033[1;33m>>> SAY POLO NOW <<<\033[0m\n'
sleep 6
$PUB false
echo "  window 1 closed. What the belief map did with it:"
grep -E "POLO|CAMERA|Camera|Polo|Sound ignored \(polo" "$OUT/belief.log" | sed 's/.*\]: /    /'
sleep 3
echo "SENSE window 2: sensing on, synthetic Polo from 45 deg left (tests TF + belief path)"
$PUB true
sleep 1
python3 "$(dirname "$0")/fake_polo.py" 45
sleep 4
lines=$(wc -l < "$OUT/belief.log")
$PUB false
for _ in $(seq 20); do (( $(wc -l < "$OUT/belief.log") > lines )) && break; sleep 0.5; done
echo "  window 2 closed. What the belief map did with it:"
tail -n +"$((lines + 1))" "$OUT/belief.log" | sed 's/.*\]: /    /'
timeout 10 ros2 topic echo --no-daemon --once /marco/belief/summary --field data > "$OUT/summary.json" 2>&1
echo "done: logs in $OUT (belief.log, person.log, audio.log, summary.json)"
