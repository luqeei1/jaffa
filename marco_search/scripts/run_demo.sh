#!/usr/bin/env bash
# One button for the whole Marco demo on the Jetson.
#
# Starts SLAM, then Nav2, then the search demo, each in its own tmux window, and starts each part
# only once the one before it is ready. Then shows a control menu: start / pause / stop / e-stop / quit.
#
#   marco_search/scripts/run_demo.sh                  bring everything up, then press s to start
#                                                     (spoken countdown, then the search; n = no countdown)
#   marco_search/scripts/run_demo.sh --start          also start the search once everything is healthy
#   marco_search/scripts/run_demo.sh --sim            dry run: search demo with sim_world only (NO robot stack)
#   marco_search/scripts/run_demo.sh -- any_sound:=true   extra search_demo.launch.py arguments after --
#
# Sensor mounts (metres / degrees from base_link = robot centre at axle height, 0.11 m above the floor;
# x forward, y left, z up). Defaults are mounting.txt (2026-12-03). Override from the environment:
#   MIC_YAW_DEG=90 marco_search/scripts/run_demo.sh
#
# Phone app: the photo upload server (marco_face_detection/api.py, port 8000) runs in window 5 from the
# start. When a new photo arrives and no round is running, Marco counts down out loud for HIDE_S
# seconds (time to hide; search_manager's COUNTDOWN), then searches. x cancels, s skips the rest.
# s from the menu also starts with the countdown; n starts without it. PHOTO_START=0 = only s / n
# start; PHOTO=0 = no server.
#
# tmux windows: 0 control (this menu), 1 slam, 2 nav, 3 search, 4 events, 5 photo (upload server), 8 res (resource_logger.py), 9 lidar (lidar_watch.py). Click a tab at the bottom
# (the mouse is on) or press Ctrl-b then the number. Closing the terminal leaves everything running;
# run this script again to get back in. Press q in the control window to stop everything.
set -u

SESSION=marco
SELF=$(readlink -f "$0")
REPO=$(cd "$(dirname "$SELF")/../.." && pwd)
MARCO_WS=${MARCO_WS:-$HOME/marco_demo_ws}
RUNS=${SLAM_RUNS_DIR:-$REPO/slam/runs}
RUN_NAME=${RUN_NAME:-demo}

# Lidar: 20 cm forward, 6 cm right (mounting.txt), dome-down (lidar_upside_down: see p3at_real
# lidar.launch.py; the L2's IMU still reads upright). Height and tilt fitted to the floor in the 3 Dec
# 14:38 run (67 scans, 2 cm residual): the optical centre is 1.26 m above the floor, not the 1.10 m
# measured to the mount (z 1.142 from base_link), and the mount leans 1.7 deg roll / 2.0 deg pitch.
# With z 0.99 and no tilt the floor came out at -0.27 m and 12 cm higher behind than in front, and
# every object 16 cm too low. It feeds SLAM and Nav2's obstacle band (21-46 cm above the floor).
LIDAR_X=${LIDAR_X:-0.20} LIDAR_Y=${LIDAR_Y:--0.06} LIDAR_Z=${LIDAR_Z:-1.142} LIDAR_UPSIDE_DOWN=${LIDAR_UPSIDE_DOWN:-true}
LIDAR_ROLL=${LIDAR_ROLL:-0.0297} LIDAR_PITCH=${LIDAR_PITCH:--0.0353}   # radians
CAM_X=${CAM_X:-0.075} CAM_Y=${CAM_Y:-0.0} CAM_Z=${CAM_Z:-0.94}
CAM_YAW_DEG=${CAM_YAW_DEG:-0} CAM_PITCH_DEG=${CAM_PITCH_DEG:-0}
MIC_X=${MIC_X:-0.0} MIC_Y=${MIC_Y:-0.0} MIC_Z=${MIC_Z:-1.02} MIC_YAW_DEG=${MIC_YAW_DEG:-180}   # mic board turned 180° (3 Dec)
# LD2450 radar on USB (FTDI cable), into the belief map. RADAR=0 = run without it.
RADAR=${RADAR:-1}
# OAK Thermal (USB Ethernet) people into the belief map. THERMAL=0 = run without it.
THERMAL=${THERMAL:-1}
# Face check before "found you" (face_node, reference photo from the phone app). FACE=0 = found on
# any close person, as before.
FACE=${FACE:-1}
# Photo upload server for the phone app, and starting a round when a photo arrives.
PHOTO=${PHOTO:-1} PHOTO_PORT=${PHOTO_PORT:-8000}
PHOTO_START=${PHOTO_START:-1}   # a new photo starts the countdown, then the round (if none is running)
HIDE_S=${HIDE_S:-10}            # countdown seconds (the spoken clip counts from ten, then "here I come")
RADAR_X=${RADAR_X:-0.14} RADAR_Y=${RADAR_Y:--0.09} RADAR_Z=${RADAR_Z:-0.59} RADAR_YAW_DEG=${RADAR_YAW_DEG:-0}
YOLO_DEVICE=${YOLO_DEVICE:-0}
# YOLO as a TensorRT FP16 engine (Orin: 22 ms per frame vs 45 ms for PyTorch). The engine is built
# below, before anything starts, if it is missing (about 9 minutes, once; rebuild after a JetPack
# upgrade by deleting rgbd/**/yolo26n_640_fp16.engine). YOLO_TRT=0 = PyTorch on YOLO_DEVICE.
YOLO_TRT=${YOLO_TRT:-1}
[[ $YOLO_DEVICE == cpu ]] && YOLO_TRT=0

# CPU: the lidar driver must never wait for the CPU, or it drops packets and SLAM runs away (26 Nov:
# fine with SLAM alone, lost after Nav2 and the search demo started, load average 20 on 6 cores).
#  - RECORD_RAW=0: the bag leaves out the raw lidar cloud and IMU (the recorder used ~60 % of a core
#    for them). trajectory.csv, the map and every other topic are still recorded. RECORD_RAW=1 = all.
#  - Nav2 and the search demo run at a lower priority (nice), so SLAM's inputs come first.
RECORD_RAW=${RECORD_RAW:-0}
# Lidar clouds stacked per RKO-LIO input (p3at_real cloud_gate.py, 4 Dec): one ~0.25 s cloud was too thin
# for its scan matching in a roomier room (still robot "turned" 60-84 deg in 10 s); 2 stacked held ~1-2 deg
# offline. LIO_STACK=1 = off (the old behaviour), 3 = more points but more smear while driving.
LIO_STACK=${LIO_STACK:-2}
# Odometry that owns odom -> base_link (what Nav2 and RTAB-Map build on), 8 Dec:
#   fused = wheels for distance + the L2's IMU gyro for heading, held exactly still when the wheels are
#           (p3at_real odom_fusion). RKO-LIO is off (LIO=auto): as a comparison it cost ~25 % of a
#           SLAM core. LIO=true runs it next to fused and logs it (lio_* columns).
#   lio   = RKO-LIO, as before. On 8 Dec it "drove" 0.02-0.14 m/s for minutes on a robot standing still
#           and saw forward motion while the robot turned on the spot: 45.7 m of path for 2.2 m of
#           wheel travel, a Nav2 goal aborted after 30 recoveries.
ODOM=${ODOM:-fused}
LIO=${LIO:-auto}   # p3at_real odometry.launch.py lio: auto = only when ODOM=lio, true = also with fused
NAV_NICE=${NAV_NICE:-5} SEARCH_NICE=${SEARCH_NICE:-10}
# CPU isolation (27 Nov): SLAM alone was steady (+-0.1 m for 3 min, no scan gaps), but with Nav2, the
# search demo and Foxglove on the same 6 cores (load 22-30) RKO-LIO fell behind (76 scan gaps in 4 min)
# and its pose ran to 93 m with the robot standing still. So SLAM (robot driver, lidar, RKO-LIO,
# RTAB-Map, bag) gets its own cores and everything else shares the rest. Children inherit this.
SLAM_CPUS=${SLAM_CPUS:-0-2} OTHER_CPUS=${OTHER_CPUS:-3-5}

SLAM_TIMEOUT=${SLAM_TIMEOUT:-180}     # s for the lidar to come up and the odometry to start
NAV_TIMEOUT=${NAV_TIMEOUT:-90}        # s for Nav2 to become active
SEARCH_TIMEOUT=${SEARCH_TIMEOUT:-120} # s for every search input to report healthy

# Do NOT set ROS_LOCALHOST_ONLY=1 here: with Fast DDS it also turns off shared-memory transport, so
# every cloud, image and costmap is copied through the network stack once per subscriber. On 27 Nov
# that made 22 % of all CPU time kernel time, RKO-LIO fell behind and its pose ran away (SLAM alone
# was fine). The defaults (shared memory on this machine) are what the 19-20 Nov runs used.
SETUP="source /opt/ros/humble/setup.bash && source '$REPO/slam/install/setup.bash' && \
source '$MARCO_WS/install/setup.bash' && export JAFFA_ROOT='$REPO' && unset ROS_LOCALHOST_ONLY && cd '$REPO'"

# The L2 lidar streams UDP; with Linux's 208 KB default socket buffer its driver dropped ~25 % of the
# packets under load (26 Nov), and RKO-LIO's position ran away (to 116 m with the robot standing still).
MIN_RMEM=4194304
UDP_FIX="sudo sysctl -w net.core.rmem_max=33554432 net.core.rmem_default=8388608 && \
echo -e 'net.core.rmem_max=33554432\nnet.core.rmem_default=8388608' | sudo tee /etc/sysctl.d/60-marco-udp.conf"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '\033[32m  OK\033[0m  %s\n' "$*"; }
bad()  { printf '\033[31m  !!\033[0m  %s\n' "$*"; }

# TensorRT engine for person_node, built here (all cores, progress on screen) rather than inside the
# launch, where it would take the search's few cores for minutes and leave the first search blind.
# The weights are looked for in person_node's order (find_model) so the node finds this engine.
prebuild_engine() {
    [[ $YOLO_TRT == 1 ]] || return 0
    local a
    for a in "$@"; do [[ $a == --sim || $a == camera:=false ]] && return 0; done
    local rgbd=$REPO/rgbd pt="" m
    for m in "$rgbd/scripts/yolo26n.pt" "$rgbd/yolo26n.pt" "$HOME/marco_ws/models/yolo26n.pt"; do
        [[ -f $m ]] && { pt=$m; break; }
    done
    local engine=${pt:-$rgbd/yolo26n.pt}
    engine="${engine%.pt}_640_fp16.engine"
    if [[ -f $engine ]]; then ok "TensorRT engine $engine"; return 0; fi
    local py=$rgbd/.venv/bin/python
    [[ -x $py ]] || py=python3
    bold "Building the YOLO TensorRT engine (first run only, about 9 minutes): $engine"
    if (cd "$rgbd" && "$py" -m scripts.build_engine --model "${pt:-yolo26n.pt}" --imgsz 640 --bench 20); then
        ok "TensorRT engine built"
        return 0
    fi
    bad "TensorRT engine build failed (see above; setup steps in rgbd/README.md, section TensorRT)."
    read -rp "      Enter = carry on with PyTorch on the GPU (about 2x slower), q then Enter = stop: " a
    [[ ${a,,} == q* ]] && return 1
    YOLO_TRT=0
    return 0
}

# ================================================================================================
# Outside tmux: checks, a clean start, then open the session.
# ================================================================================================
if [[ ${1:-} != --inside ]]; then
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "The demo is already running: reattaching (press q in window 0 to stop it)."
        exec tmux attach -t "$SESSION"
    fi
    for f in /opt/ros/humble/setup.bash "$REPO/slam/install/setup.bash" "$MARCO_WS/install/setup.bash"; do
        [[ -f $f ]] || { bad "missing $f (build it first, see marco_search/README.md)"; read -rp "Enter to close"; exit 1; }
    done
    # Anything left over from an earlier run (a second Nav2, an orphaned driver) breaks this one.
    dry=$(bash -c "$SETUP && ros2 run p3at_real stop_all.sh --dry-run" 2>&1)
    if ! grep -q "Nothing running" <<< "$dry"; then
        echo "$dry"
        read -rp "Robot/ROS processes are already running. Stop them and start fresh? [Y/n] " a
        [[ ${a,,} == n* ]] && exit 1
        bash -c "$SETUP && ros2 run p3at_real stop_all.sh"
    fi
    prebuild_engine "$@" || exit 1
    tmux new-session -d -s "$SESSION" -n control -x 200 -y 50 env YOLO_TRT="$YOLO_TRT" bash "$SELF" --inside "$@"
    tmux set -t "$SESSION" mouse on > /dev/null
    tmux set -t "$SESSION" remain-on-exit off > /dev/null
    exec tmux attach -t "$SESSION"
fi
shift   # --inside

# ================================================================================================
# Inside tmux window 0: bring the parts up in order, then the control menu.
# ================================================================================================
AUTOSTART=0 SIM=0 EXTRA=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --start) AUTOSTART=1 ;;
        --sim)   SIM=1 ;;
        --)      shift; EXTRA=("$@"); break ;;
        *)       EXTRA+=("$1") ;;
    esac
    shift
done
set +u; eval "$SETUP"; set -u     # ROS setup files use unset variables
taskset -cp "$OTHER_CPUS" $$ > /dev/null 2>&1   # this menu, its checks and the state reader stay off the SLAM cores
trap 'echo; echo "(Ctrl-C ignored here: press q to stop everything)"' INT

# Every check below asks the ROS 2 daemon (ros2 topic echo, ros2 lifecycle). stop_all.sh stops it,
# and one started in that moment can be left broken ("RuntimeError: !rclpy.ok()"): every check
# then fails although the nodes are fine (26 Nov: "RTAB-Map publishing /map: not ready"). So start
# a fresh one now, after every stop_all, and whenever a check keeps failing.
fresh_daemon() { ros2 daemon stop > /dev/null 2>&1; ros2 daemon start > /dev/null 2>&1; sleep 2; }
fresh_daemon

window() {  # window <name> <command>: run it in a new tmux window that stays open afterwards
    tmux new-window -d -t "$SESSION" -n "$1" \
        bash -c "$SETUP && $2; echo; echo '[$1 exited] this shell stays open'; exec bash"
}

window_exited() { tmux capture-pane -p -t "$SESSION:$1" -S -200 2>/dev/null | grep -qF "[$1 exited]"; }
wait_for() {  # wait_for <timeout s> <label> <command...>: retry the command until it succeeds
    # WATCH_WINDOW=<name> wait_for ...: give up at once if that tmux window's command has exited
    # (8 Dec: SLAM died at once with "No executable found" and this waited the full 180 s)
    local timeout=$1 label=$2 t0=$SECONDS; shift 2
    printf '  ..  %s ' "$label"
    local fails=0
    until "$@" > /dev/null 2>&1; do
        if (( SECONDS - t0 > timeout )); then printf '\n'; bad "$label: not ready after ${timeout}s"; return 1; fi
        if [[ -n ${WATCH_WINDOW:-} ]] && window_exited "$WATCH_WINDOW"; then
            printf '\n'; bad "$label: the $WATCH_WINDOW window stopped. Its last lines:"
            tmux capture-pane -p -t "$SESSION:$WATCH_WINDOW" -S -200 | grep -v '^\s*$' | tail -8 | sed 's/^/        /'
            return 1
        fi
        fails=$((fails + 1))
        if (( fails % 10 == 0 )); then printf 'd'; fresh_daemon; fi   # d = restarted the ROS 2 daemon
        printf '.'
        if read -rsn1 -t 2 key && [[ $key == q ]]; then     # q while starting up: stop everything
            printf '\n'; bad "stopped by you while starting up"
            ros2 run p3at_real stop_all.sh
            tmux kill-session -t "$SESSION"; exit 0
        fi
    done
    printf '\n'; ok "$label ($((SECONDS - t0)) s)"
}

slam_initialised() {   # the newest run folder (made after we started) says the odometry is up, or gave up
    local log=$RUNS/latest/console.log
    [[ -f $log && $(stat -c %Y "$log") -ge $START_TIME ]] || return 1
    if [[ $ODOM == fused ]]; then   # wheels + gyro streaming, and the lidar clouds steady
        grep -q "/odometry/fused steady" "$log" && grep -q "/unilidar/cloud steady" "$log"
    else
        grep -qE "Odometry map frame initialized|Cannot initialize" "$log"
    fi
}
# RKO-LIO's first scan came before any IMU message: it then never initialises (no gravity alignment),
# and the wait above used to run out after 180 s (3 Dec). Restart SLAM instead.
slam_init_failed() { grep -q "Cannot initialize" "$RUNS/latest/console.log" &&
                     ! grep -q "Odometry map frame initialized" "$RUNS/latest/console.log"; }
start_tilt_deg() {  # how far from level RKO-LIO thinks the robot started (degrees), from its init line
    grep -o "Estimated initial rotation \[se(3)\] is .*" "$RUNS/latest/console.log" | tail -1 |
        awk '{ printf "%.0f", sqrt($6 * $6 + $7 * $7) * 57.2958 }'
}
MAX_START_TILT_DEG=${MAX_START_TILT_DEG:-11}   # the floor is level: more than this = a bad IMU start
# RKO-LIO's gyro bias is estimated once at start and kept: a still L2 measures ~0.005 rad/s. 0.086 made
# a standing robot "turn" 120 deg and "drive" 2 m in 40 s (3 Dec).
MAX_GYRO_BIAS=${MAX_GYRO_BIAS:-0.05}           # rad/s (a gated start that held still: 0.033)
STILL_SETTLE_S=${STILL_SETTLE_S:-5}           # RKO-LIO settles up to ~4 deg / 0.14 m in its first s
STILL_CHECK_S=${STILL_CHECK_S:-10}             # then s of watching the still robot before READY
MAX_STILL_DRIFT_M=${MAX_STILL_DRIFT_M:-0.10} MAX_STILL_TURN_DEG=${MAX_STILL_TURN_DEG:-3}
start_gyro_bias() {  # RKO-LIO's gyro bias estimate (rad/s, norm), from its init line
    grep -o "gyro bias: .*" "$RUNS/latest/console.log" | tail -1 |
        awk '{ printf "%.3f", sqrt($3 * $3 + $4 * $4 + $5 * $5) }'
}
# trajectory.csv columns of the odometry in use (p3at_real run_logger.py): x, y, yaw, v
NAV_ODOM_TOPIC=/odometry/fused; [[ $ODOM == fused ]] || NAV_ODOM_TOPIC=/rko_lio/odom   # Nav2's odom_topic
odom_cols() { [[ $ODOM == fused ]] && echo "14,15,16,17" || echo "4,5,6,7"; }
slam_still() {  # 0 if the odometry stayed put while the robot stood still; prints the drift
    python3 - "$RUNS/latest/trajectory.csv" "$MAX_STILL_DRIFT_M" "$MAX_STILL_TURN_DEG" "$STILL_CHECK_S" "$(odom_cols)" <<'PY'
import math, sys
cx, cy, cyaw, _ = (int(c) for c in sys.argv[5].split(","))
rows = []
try:
    for line in open(sys.argv[1]):
        f = line.strip().split(",")
        try:
            rows.append((float(f[cx]), float(f[cy]), float(f[cyaw])))   # odometry x, y, yaw
        except (ValueError, IndexError):
            pass
except OSError:
    pass
rows = rows[-int(float(sys.argv[4]) * 5):]                       # the last STILL_CHECK_S (5 Hz log)
if len(rows) < 10:
    print("no odometry positions logged yet"); sys.exit(0)       # nothing to judge: do not block
x0, y0, a0 = rows[0]
moved = max(math.hypot(x - x0, y - y0) for x, y, _ in rows)
turned = max(abs(math.degrees(math.atan2(math.sin(a - a0), math.cos(a - a0)))) for _, _, a in rows)
print(f"{moved:.2f} m, {turned:.1f} deg over {len(rows)} positions")
sys.exit(0 if moved <= float(sys.argv[2]) and turned <= float(sys.argv[3]) else 1)
PY
}
start_slam() {  # start_slam: SLAM in window 1, wait for RKO-LIO, retry if it started tilted
    local attempt tilt gyro drift
    for attempt in 1 2 3; do
        START_TIME=$(date +%s)
        # SLAM_AUX_CPUS: the bag recorder, run_logger and teleop_receiver move to the other cores
        # (odometry.launch.py / robot.launch.py): they only record or poll, and shared SLAM's cores.
        window slam "SLAM_AUX_CPUS=$OTHER_CPUS taskset -c $SLAM_CPUS ros2 run p3at_real run_slam.sh $RUN_NAME lidar_x:=$LIDAR_X lidar_y:=$LIDAR_Y lidar_z:=$LIDAR_Z lidar_roll:=$LIDAR_ROLL lidar_pitch:=$LIDAR_PITCH lidar_upside_down:=$LIDAR_UPSIDE_DOWN \
lio_stack:=$LIO_STACK record_raw:=$([[ $RECORD_RAW == 1 ]] && echo true || echo false) odom_source:=$ODOM lio:=$LIO"
        WATCH_WINDOW=slam wait_for "$SLAM_TIMEOUT" "odometry ($ODOM) started" slam_initialised || return 1
        tilt=$(start_tilt_deg)
        gyro=$(start_gyro_bias)
        if [[ $ODOM == fused ]]; then
            # RKO-LIO's start (tilt, gyro bias) no longer moves the robot's pose: nothing to restart for
            ok "odometry: wheels + gyro (odom_fusion)$([[ $LIO == true ]] && echo '; RKO-LIO runs for comparison')"
            sleep 2
            if drift=$(slam_still); then
                ok "odometry holds still ($drift)"; return 0
            fi
            bad "odometry moved on a still robot ($drift): are the wheels turning? Restarting SLAM ($attempt/3)"
        elif slam_init_failed; then
            bad "RKO-LIO could not initialise (no IMU data at its first scan). Restarting SLAM ($attempt/3)"
        elif [[ -z $tilt || $tilt -gt $MAX_START_TILT_DEG ]]; then
            bad "SLAM started ${tilt:-?} deg from level (bad IMU data at start): the map would be tilted. Restarting SLAM ($attempt/3)"
        elif [[ -z $gyro ]] || awk -v g="$gyro" -v m="$MAX_GYRO_BIAS" 'BEGIN { exit !(g > m) }'; then
            bad "SLAM's gyro bias is ${gyro:-?} rad/s (a still L2 is ~0.005): it would drift as if turning. Restarting SLAM ($attempt/3)"
        else
            ok "SLAM started level (${tilt} deg, gyro bias ${gyro} rad/s)"
            printf '  ..  keep the robot still: checking SLAM does not drift (%s s)\n' "$((STILL_SETTLE_S + STILL_CHECK_S))"
            sleep "$((STILL_SETTLE_S + STILL_CHECK_S))"
            if drift=$(slam_still); then
                ok "SLAM holds still ($drift)"; return 0
            fi
            bad "SLAM drifted on a still robot ($drift; limit ${MAX_STILL_DRIFT_M} m, ${MAX_STILL_TURN_DEG} deg). Restarting SLAM ($attempt/3)"
        fi
        tmux kill-window -t "$SESSION:slam" 2>/dev/null
        ros2 run p3at_real stop_all.sh > /dev/null 2>&1
        fresh_daemon
        sleep 1
    done
    bad "SLAM kept starting badly: check the lidar mount (lidar_upside_down) and that the robot is on level ground"
    return 1
}
map_published() { timeout 6 ros2 topic echo --once /map --field info.width; }
nav2_active()   { [[ $(timeout 8 ros2 lifecycle get /bt_navigator 2>/dev/null) == active* ]] &&
                  [[ $(timeout 8 ros2 lifecycle get /collision_monitor 2>/dev/null) == active* ]]; }

# One long-lived subscriber keeps the latest /marco/search/state in a file. Polling with
# "ros2 topic echo --once" started a new DDS participant every few seconds, and every node on the
# robot had to answer each one (discovery), which slowed the lidar driver down.
STATE_FILE=$(mktemp /tmp/marco_state.XXXXXX)
STATE_READER=""
start_state_reader() {
    [[ -n $STATE_READER ]] && kill -0 "$STATE_READER" 2>/dev/null && return
    ( ros2 topic echo /marco/search/state std_msgs/msg/String --field data 2>/dev/null |
        while IFS= read -r line; do
            [[ $line == "{"* ]] && printf '%s\n' "$line" > "$STATE_FILE.tmp" && mv -f "$STATE_FILE.tmp" "$STATE_FILE"
        done ) &
    STATE_READER=$!
}
STATE_JSON=""
read_state() {   # latest state, if search_manager sent one in the last 5 s (it publishes at 2 Hz)
    STATE_JSON=""
    [[ -s $STATE_FILE ]] && (( $(date +%s) - $(stat -c %Y "$STATE_FILE") < 5 )) && STATE_JSON=$(cat "$STATE_FILE")
    return 0
}

slam_sane() {  # slam_sane [quiet]: 0 if SLAM's position is believable (trajectory.csv of this run)
    python3 - "$RUNS/latest/trajectory.csv" "${1:-}" "$(odom_cols)" <<'PY'
import math, sys
cx, cy, _, cv = (int(c) for c in sys.argv[3].split(","))
rows = []
try:
    for line in open(sys.argv[1]):
        f = line.strip().split(",")
        try:   # odometry x, y, v (the pose Nav2 uses), wheel x, y, v (p2os, cannot run away), wheel logged?
            rows.append(tuple(float(f[i] or 0) for i in (cx, cy, cv, 9, 10, 12)) + (f[9] != "",))
        except (ValueError, IndexError):
            pass
except OSError:
    sys.exit(0)
if len(rows) < 10:
    sys.exit(0)                                  # not enough data yet: nothing to judge
recent = rows[-50:]                              # last 10 s at 5 Hz
jumps = [math.dist(a[:2], b[:2]) for a, b in zip(recent, recent[1:])]
fastest = max(abs(r[2]) for r in recent)
wheel_path = sum(math.dist(a[3:5], b[3:5]) for a, b in zip(rows, rows[1:]))
lio_from_start = math.dist(rows[-1][:2], rows[0][:2])
why = []
if max(jumps) > 0.4: why.append(f"jumped {max(jumps):.1f} m in 0.2 s")
if fastest > 1.5: why.append(f"speed {fastest:.1f} m/s")
wheels_logged = all(r[6] for r in rows[-50:])  # /odom arriving (all zeros = the wheels have not rolled)
if wheels_logged and lio_from_start > 1.5 * wheel_path + 1.0:
    why.append(f"{lio_from_start:.1f} m from the start, but the wheels only rolled {wheel_path:.1f} m")
if lio_from_start > 10.0:                        # beyond the belief map (x -6..10, y -8..8 m)
    why.append(f"{lio_from_start:.1f} m from where SLAM started")
if why:
    if sys.argv[2] != "quiet":
        print("SLAM position is running away: " + ", ".join(why))
    sys.exit(1)
PY
}

lan_ip() {  # the address a laptop can reach (Wi-Fi), not the lidar link (192.168.1.x)
    ip route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}' | head -1
}

health() {  # health [quiet]: 0 if every input of the search is healthy; prints what is missing
    read_state
    STATE_JSON=$STATE_JSON SIM=$SIM RADAR=$RADAR THERMAL=$THERMAL FACE=$FACE python3 - "${1:-}" <<'EOF'
import json, os, sys
try:
    s = json.loads(os.environ["STATE_JSON"])
except Exception:
    print("      search_manager not answering yet"); sys.exit(1)
h = s.get("health", {})
need = ["tf_map_to_base", "goto_point_listening", "cmd_vel_mux_seen", "belief_node",
        "person_node", "audio_node", "speech_node"]
if os.environ.get("RADAR") == "1":
    need.append("radar_publisher")              # in sim, sim_world publishes the radar
if os.environ.get("FACE") == "1":
    need.append("face_node")
if os.environ.get("THERMAL") == "1" and os.environ.get("SIM") != "1":
    need.append("thermal_node")                 # no simulated thermal camera
if os.environ.get("SIM") == "1":
    need.remove("cmd_vel_mux_seen")             # sim_world has no velocity mux
missing = [k for k in need if not h.get(k)]
age = h.get("nav2_costmap_age_s")               # sim_world publishes its costmap only once (latched)
if os.environ.get("SIM") != "1" and (age is None or age > 5):
    missing.append("nav2_costmap")
if missing and sys.argv[1] != "quiet":
    print("      waiting for: " + ", ".join(missing))
sys.exit(1 if missing else 0)
EOF
}
search_healthy() { health quiet; }

SILENT=0
SEARCH_STARTED=0
status_line() {
    [[ $SEARCH_STARTED -eq 1 ]] && start_state_reader     # restarts it if it died
    read_state
    if [[ -z $STATE_JSON ]]; then
        SILENT=$((SILENT + 1))
        if (( SILENT == 1 || SILENT % 6 == 0 )); then          # once, then about every minute
            if [[ $SEARCH_STARTED -eq 0 ]]; then
                echo "  (search demo not started: the step above failed. Press q, fix it, run again)"
            else
                echo "  (search_manager not answering: restarting the ROS 2 daemon; if it stays, look at window 3)"
                fresh_daemon
            fi
        fi
        return
    fi
    SILENT=0
    STATE_JSON=$STATE_JSON python3 - <<'EOF'
import json, os
try:
    s = json.loads(os.environ["STATE_JSON"])
    r = s.get("robot") or ["?", "?", "?"]
    print(f"  phase {s.get('phase')}  cycle {s.get('cycle')}  e-stop {s.get('estop')}  "
          f"robot {r}  | {s.get('reason')}")
except Exception:
    print("  (search_manager not answering)")
EOF
}

# Sent 3 times, 0.2 s apart (8 Dec): a single "ros2 topic pub --once" was lost ~2 times in 5 (the publisher
# sees search_manager before search_manager has matched it), so s / n / x / E sometimes did nothing.
# Every command is safe to repeat: "already running", "already searching", or the same stop/pause/reset.
cmd()   { ros2 topic pub -w 1 -t 3 -r 5 /marco/search/command std_msgs/msg/String "{data: $1}" > /dev/null && ok "sent $1"; }

FACE_DIR=$REPO/marco_face_detection
PHOTO_FILE=$FACE_DIR/reference.jpg
photo_mtime() { stat -c %Y "$PHOTO_FILE" 2>/dev/null || echo 0; }
start_photo_server() {  # window 5: the phone app's upload server (api.py saves reference.jpg)
    [[ $PHOTO -eq 1 ]] || return 0
    if ss -ltn 2>/dev/null | grep -q ":$PHOTO_PORT\b"; then
        ok "something already listens on port $PHOTO_PORT (an upload server you started?): using it"
        return 0
    fi
    # python -m uvicorn, not face_env/bin/uvicorn: the venv was made in ~/marco_face_detection and
    # moved, so its scripts' #! lines point at a python that is gone (the python link still works).
    if ! "$FACE_DIR/face_env/bin/python" -c "import uvicorn, fastapi" 2>/dev/null; then
        bad "$FACE_DIR/face_env has no uvicorn/fastapi: the phone app cannot upload photos (PHOTO=0 hides this)"
        return 0
    fi
    tmux new-window -d -t "$SESSION:5" -n photo \
        bash -c "cd '$FACE_DIR' && taskset -c $OTHER_CPUS face_env/bin/python -m uvicorn api:app --host 0.0.0.0 --port $PHOTO_PORT; \
echo; echo '[photo exited] this shell stays open'; exec bash"
    local ip; ip=$(lan_ip); ip=${ip:-$(hostname -I 2>/dev/null | awk '{print $1}')}
    ok "photo upload server: http://$ip:$PHOTO_PORT (window 5)"
    # The APK has the address built in (marco_expo/face_detection/marco/App.tsx API_URL).
    local app_url
    app_url=$(grep -oE 'API_URL = "http://[0-9.]+:[0-9]+' "$REPO/marco_expo/face_detection/marco/App.tsx" 2>/dev/null | cut -d'"' -f2)
    if [[ -n $app_url && $app_url != "http://$ip:$PHOTO_PORT" ]]; then
        bad "the app sends photos to $app_url, but this Jetson is $ip: the upload will fail"
        echo "      (change API_URL in marco_expo/face_detection/marco/App.tsx and rebuild the APK, or join the app's network)"
    fi
}

search_phase() { read_state; [[ -n $STATE_JSON ]] && STATE_JSON=$STATE_JSON python3 -c \
    'import json, os; print(json.loads(os.environ["STATE_JSON"]).get("state", ""))' 2>/dev/null; }

LAST_PHOTO=$(photo_mtime)
watch_photo() {  # a new photo from the app: search_manager counts down out loud, then starts the round
    local m; m=$(photo_mtime)
    if [[ $m != "$LAST_PHOTO" ]]; then
        LAST_PHOTO=$m
        bold "New photo from the app: Marco will look for this player."
        if [[ $PHOTO_START -ne 1 ]]; then
            echo "      press s to start the round"
        elif [[ $READY -ne 1 ]]; then
            echo "      the demo is not ready, so the round does not start by itself (press s once it is)"
        else
            case $(search_phase) in
                IDLE|FOUND|"")
                    cmd countdown
                    echo "      Go and hide! Marco counts down from $HIDE_S out loud, then searches  (s = start now, x = cancel)" ;;
                COUNTDOWN)
                    echo "      the countdown is already running: Marco will look for the new photo" ;;
                *)  echo "      a round is running: the new photo is used from the next face check"
                    echo "      (x then s starts a fresh round for the new player)" ;;
            esac
        fi
    fi
}
estop() { ros2 topic pub -w 1 -t 3 -r 5 /estop std_msgs/msg/Bool "{data: $1}" > /dev/null && ok "e-stop $1"; }
# s: every new round starts with the spoken countdown (8 Dec: s used to send "start", which skips it, so
# rounds started from the keyboard were silent). During the countdown s skips the rest; while paused it
# resumes. n starts at once without the countdown. HIDE_S=0 = no countdown anywhere.
start_round() {
    case $(search_phase) in
        IDLE|FOUND|"")
            cmd countdown
            echo "      Go and hide! Marco counts down from $HIDE_S out loud, then searches  (s = start now, x = cancel)" ;;
        *)  cmd start ;;   # COUNTDOWN: skip the rest; PAUSED: resume; searching: "already searching"
    esac
}

LAUNCH_ARGS="yolo_device:=$YOLO_DEVICE yolo_trt:=$([[ $YOLO_TRT == 1 ]] && echo true || echo false) cam_x:=$CAM_X cam_y:=$CAM_Y cam_z:=$CAM_Z cam_yaw_deg:=$CAM_YAW_DEG \
cam_pitch_deg:=$CAM_PITCH_DEG mic_x:=$MIC_X mic_y:=$MIC_Y mic_z:=$MIC_Z mic_yaw_deg:=$MIC_YAW_DEG \
radar:=$([[ $RADAR == 1 ]] && echo true || echo false) thermal:=$([[ $THERMAL == 1 ]] && echo true || echo false) face:=$([[ $FACE == 1 ]] && echo true || echo false) radar_x:=$RADAR_X radar_y:=$RADAR_Y radar_z:=$RADAR_Z \
radar_yaw_deg:=$RADAR_YAW_DEG countdown_s:=$HIDE_S"
EXTRA_STR=""
[[ ${#EXTRA[@]} -gt 0 ]] && EXTRA_STR=$(printf '%q ' "${EXTRA[@]}")
LAUNCH_ARGS+=" $EXTRA_STR"
START_TIME=$(date +%s)
READY=1
start_photo_server

if [[ $SIM -eq 1 ]]; then
    bold "SIM dry run: sim_world stands in for the robot, Nav2 and the child. No robot stack."
    window search "ros2 launch marco_search search_demo.launch.py sim:=true face:=$([[ $FACE == 1 ]] && echo true || echo false) $EXTRA_STR"
    SEARCH_STARTED=1
    start_state_reader
    wait_for "$SEARCH_TIMEOUT" "search demo healthy (sim)" search_healthy || READY=0
else
    rmem=$(cat /proc/sys/net/core/rmem_default 2>/dev/null || echo 0)
    if (( rmem < MIN_RMEM )); then
        bad "UDP receive buffers are small (${rmem} bytes): the lidar driver drops packets and SLAM drifts."
        echo "      Fix once (needs your password), in another terminal:"
        echo "        $UDP_FIX"
        read -rp "      Press Enter to carry on anyway, or q then Enter to stop: " a
        [[ ${a,,} == q* ]] && { tmux kill-session -t "$SESSION"; exit 1; }
    else
        ok "UDP receive buffers ${rmem} bytes"
    fi
    # Resource logger (window 8, read-only): CPU per core and per process, RAM, GPU, temperatures, power,
    # network into <run folder>/resources.csv + processes.csv every 5 s. Summary after the run:
    #   python3 marco_search/scripts/resource_logger.py summary
    tmux new-window -d -t "$SESSION:8" -n res \
        bash -c "taskset -c $OTHER_CPUS nice -n 15 python3 '$REPO/marco_search/scripts/resource_logger.py' \
log '$RUNS/latest' --since $(date +%s); exec bash"
    bold "1/3  SLAM (window 1).  KEEP THE ROBOT STILL until this says READY.  (q = stop)"
    start_slam || READY=0
    # Lidar watcher (window 9, read-only): logs what the lidar driver is doing whenever its socket backs
    # up, which started the 15:35 SLAM runaway on 30 Nov. Output: <run folder>/lidar_watch.log
    tmux new-window -d -t "$SESSION:9" -n lidar \
        bash -c "taskset -c $OTHER_CPUS python3 '$REPO/marco_search/scripts/lidar_watch.py' \
'$(readlink -f "$RUNS/latest")/lidar_watch.log'; exec bash"
    [[ $READY -eq 1 ]] && { wait_for 60 "RTAB-Map publishing /map" map_published || READY=0; }
    if [[ $READY -eq 1 ]]; then
        sleep 10                                   # 10 s of standing still to judge SLAM by
        if slam_sane; then ok "SLAM position steady"; else READY=0; fi
    fi

    if [[ $READY -eq 1 ]]; then
        bold "2/3  Nav2 (window 2)"
        window nav "taskset -c $OTHER_CPUS nice -n $NAV_NICE ros2 launch p3at_real nav.launch.py odom_topic:=$NAV_ODOM_TOPIC"
        WATCH_WINDOW=nav wait_for "$NAV_TIMEOUT" "Nav2 active" nav2_active || READY=0
    fi
    if [[ $READY -eq 1 ]]; then
        bold "3/3  Search demo (window 3): audio, camera, belief map, search loop, goto_point, Foxglove"
        window search "taskset -c $OTHER_CPUS nice -n $SEARCH_NICE ros2 launch marco_search search_demo.launch.py $LAUNCH_ARGS"
        SEARCH_STARTED=1
        start_state_reader
        sleep 5
        WATCH_WINDOW=search wait_for "$SEARCH_TIMEOUT" "every search input healthy" search_healthy || { health; READY=0; }
        if [[ $READY -eq 1 ]]; then
            if slam_sane; then ok "SLAM position still steady with everything running"; else READY=0; fi
        fi
    fi
fi
window events "taskset -c $OTHER_CPUS ros2 topic echo /marco/search/events std_msgs/msg/String --field data"

IP=$(lan_ip); IP=${IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}
if [[ $READY -eq 1 ]]; then
    bold "READY.  Foxglove: ws://$IP:8765  (layout marco_search/foxglove/marco_simple_layout.json)"
    [[ $AUTOSTART -eq 1 ]] && start_round
else
    bold "NOT READY: look at the window that failed (tabs at the bottom), fix it, or press q and run again."
fi

menu() {
    echo
    echo "  s start (spoken countdown, then search) / skip countdown / resume   n start now (no countdown)"
    echo "  p pause   x stop search   r reset belief   E E-STOP   u release e-stop"
    echo "  h health   1-5 show slam/nav/search/events/photo window   q QUIT (stop everything)"
    [[ $PHOTO_START -eq 1 ]] && echo "  (a new photo from the app starts a ${HIDE_S} s spoken countdown, then the round)"
}
menu
LAST_STATUS=$SECONDS
while true; do
    if read -rsn1 -t 1 key; then
        case $key in
            s) start_round ;;
            n) cmd start ;;
            p) cmd pause ;;
            x) cmd stop ;;
            r) cmd reset ;;
            E|e) estop true ;;
            u) estop false ;;
            h) health && ok "all inputs healthy"; status_line ;;
            [1-5]) tmux select-window -t "$SESSION:$key" ;;
            q) read -rp "  Stop everything? [y/N] " a
               if [[ ${a,,} == y* ]]; then
                   cmd stop 2>/dev/null
                   ros2 run p3at_real stop_all.sh
                   [[ $SIM -eq 0 ]] && echo "Run folder (bag, map, logs): $(readlink -f "$RUNS/latest")"
                   [[ $SIM -eq 0 ]] && echo "CPU / memory breakdown: python3 $REPO/marco_search/scripts/resource_logger.py summary"
                   read -rp "Enter to close" _
                   tmux kill-session -t "$SESSION"
                   exit 0
               fi ;;
            *) menu ;;
        esac
    else
        watch_photo
        (( SECONDS - LAST_STATUS < 10 )) && continue
        LAST_STATUS=$SECONDS
        status_line
        # Safety: SLAM losing its position while searching -> pause (cancels the Nav2 goal) once.
        if [[ $SIM -eq 0 && $SEARCH_STARTED -eq 1 ]]; then
            if slam_sane quiet; then
                SLAM_BAD=0
            elif [[ ${SLAM_BAD:-0} -eq 0 ]]; then
                SLAM_BAD=1
                bad "$(slam_sane)"
                bad "Pausing the search (press E for the e-stop). Restart with q, then run again."
                cmd pause
            fi
        fi
    fi
done
