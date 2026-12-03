#!/usr/bin/env bash
# Mic check: tells you when to clap and when to say "Polo", then shows what audio_node heard.
# The robot does not move. Runs on ROS domain 77, so it cannot reach anything else.
#
#   marco_search/scripts/mic_check.sh              demo sensitivity (10 dB above the room)
#   marco_search/scripts/mic_check.sh 6            even more sensitive
#   marco_search/scripts/mic_check.sh 20           the old setting, for comparison
set -u
TRIGGER_DB=${1:-10}           # search_demo.launch.py polo_trigger_db default
MIN_CONF=0.15                 # belief_node polo_min_confidence (search_demo.yaml)
LOG=$HOME/marco_bench_logs/mic_check.log
mkdir -p "$(dirname "$LOG")"
set +u
source /opt/ros/humble/setup.bash
source "$HOME/marco_demo_ws/install/setup.bash"
set -u
export ROS_DOMAIN_ID=77 PYTHONUNBUFFERED=1

setsid ros2 run marco_audio audio_node --ros-args -p trigger_db:="$TRIGGER_DB" > "$LOG" 2>&1 &
PID=$!
trap 'kill -INT -- -$PID 2>/dev/null; sleep 2; kill -9 -- -$PID 2>/dev/null' EXIT

big() { printf '\n\033[1;33m>>> %s <<<\033[0m\n' "$*"; }

echo "Starting the microphone (about 10 s). STAY QUIET while it measures the room..."
for _ in $(seq 40); do grep -q "Listening\.$" "$LOG" && break; sleep 0.5; done
if ! grep -q "Listening\.$" "$LOG"; then echo "audio_node did not start. Last lines:"; tail -15 "$LOG"; exit 1; fi
grep -o "Background.*" "$LOG"

try() {  # try <what to do> <how many seconds to wait afterwards>
    local before; before=$(wc -l < "$LOG")
    echo; read -rp "Press Enter when you are ready to $1 ... " _
    for n in 3 2 1; do printf '  %s...' "$n"; sleep 1; done
    big "$1 NOW"
    sleep "$2"
    local heard; heard=$(tail -n +"$((before + 1))" "$LOG" | grep -E "#[0-9]+:" | sed 's/.*\]: //')
    if [[ -z $heard ]]; then
        echo "  heard: NOTHING (too quiet for the trigger level)"
    else
        echo "$heard" | sed 's/^/  heard: /'
        if grep -q "keyword POLO" <<< "$heard"; then
            conf=$(grep "keyword POLO" <<< "$heard" | head -1 | sed -E 's/.*confidence ([0-9.]+).*/\1/')
            if awk -v c="$conf" -v m="$MIN_CONF" 'BEGIN { exit !(c >= m) }'; then
                echo -e "  \033[32mGOOD: POLO recognised, direction confidence $conf (>= $MIN_CONF, the belief map will use it)\033[0m"
            else
                echo -e "  \033[33mPOLO recognised, but direction confidence $conf < $MIN_CONF: the belief map would ignore it\033[0m"
            fi
        fi
    fi
}

echo
echo "Stand about 2 m from the robot. Each step: press Enter, wait for the countdown, then act on NOW."
try "CLAP once" 3
try "say POLO (normal voice)" 4
try "say POLO (normal voice, from a different side)" 4
try "SHOUT POLO" 4

echo
echo "Done. Full log: $LOG"
echo "If a POLO was still not heard: run it again as  $0 6  (more sensitive)."
