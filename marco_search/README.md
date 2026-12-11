# RGBD-only person search

On the `rgbd_only` branch, person detection and search use only the RealSense RGB and aligned
depth. Microphone bearings, LD2450 radar and OAK Thermal evidence are disabled, including
subscriptions to separately running sensor nodes. Search stops use the existing look-only
path (`look_s: 3.0`), then update the belief, plan and drive as before. RGB face verification,
the phone-photo countdown, spoken prompts and found announcements remain enabled.

LiDAR, wheel/IMU odometry, SLAM, Nav2 and collision monitoring are unchanged.

Run the same command on the Jetson after rebuilding and sourcing the workspaces:

```bash
marco_search/scripts/run_demo.sh
```

For a dry run: `marco_search/scripts/run_demo.sh --sim`.
Direct launch: `ros2 launch marco_search search_demo.launch.py` (with SLAM and Nav2 running).
The launch rejects `audio:=true`, `radar:=true`, `thermal:=true`, `any_sound:=true` and
`camera:=false`. Voice output starts `speech_node` alone; microphone capture is not started.
`RADAR` and `THERMAL` environment overrides do not enable those inputs on this branch.

The reference below describes the original multisensor implementation. Its non-RGBD input
options and Marco/Polo fallback are inactive on this branch.

# marco_search: the integration demo loop

This package joins the sensor stack to the navigation stack. Marco stops at least every 10 s, calls
"Marco", looks with the RGB-D camera and the OAK Thermal camera and listens for "Polo". He then updates the belief map of
where the child is, picks the next point to drive to and sends it to Nav2. He stops when the camera
sees a person close in front of him and says "found you".

The fusion maths is Sid's `sensor_fusion/sensor_fusion.py`, imported unchanged: its
`BeliefMapFilter`, `visual_likelihood` and `audio_likelihood`. The Polo adapter is
`sensor_fusion/marco_audio_bridge.py:sound_observation`. The person detector is `rgbd/core`
(YOLO plus aligned depth). The ears and voice are `marco_audio`. Navigation is `p3at_real`
(`goto_point.py`, Nav2, collision monitor, `cmd_vel_mux`).

```mermaid
flowchart LR
    mic(["ReSpeaker"]) --> audio["audio_node<br/>(marco_audio)"]
    cam(["RealSense"]) --> person["person_node<br/>YOLO + depth"]
    audio -->|"/marco/audio/sound_event<br/>Polo bearing"| belief["belief_node<br/>Sid's BeliefMapFilter"]
    person -->|"/marco/person/detections"| belief
    radar(["LD2450 radar<br/>(USB, radar:=true)"]) -.-> rpub["radar_publisher"]
    rpub -.->|"/radar/targets"| belief
    therm(["OAK Thermal<br/>(USB Ethernet)"]) --> tnode["thermal_node"]
    person -.->|"/marco/person/depth"| tnode
    tnode -->|"/marco/thermal/detections"| belief
    slam["SLAM: RTAB-Map + RKO-LIO<br/>TF map → base_link"] -.->|TF at each<br/>measurement's time| belief
    belief -->|"/marco/belief/probability"| manager["search_manager<br/>state machine + planner"]
    manager -->|"/marco/speech/say"| speech["speech_node"]
    manager -->|"/marco/search/sensing"| person
    manager -->|"/goto/goal (map frame)"| goto["goto_point.py --listen"]
    goto --> nav2["Nav2 → collision monitor → cmd_vel_mux → p2os"]
    costmap["/global_costmap/costmap"] -.-> manager
```

## One search cycle

| Phase | What happens | Default length |
|---|---|---|
| `SENSE/settle` | The goal is cancelled and the robot comes to rest | 0.8 s |
| `SENSE/call` | The camera detector switches on and Marco says "Marco" | the 0.7 s clip |
| `SENSE/listen` | The child has time to answer, plus the keyword spotter's delay. No Polo, or one with direction confidence under 0.5: call "Marco" again, at most 2 calls per stop, then carry on. **Explore first:** stops 1-3 of a round only look (camera + thermal, 3 s, no "Marco"); from stop 4 every 2nd stop calls | 3.7 + 1.3 s per call, 3 s at a look-only stop |
| `SENSE/update` | The camera switches off and the belief map applies this stop's evidence (radar, thermal, then camera). The planner waits for the last of them (`sense_closed`), so it always sees the camera's update | under 2 s |
| `MOVE` | The planner's goal goes to Nav2, and the robot drives until it arrives or 10 s pass. An `approach` (and a face check's `closer` move) is not cut off at 10 s: it drives to its goal and stops once (at most 40 s, `search.approach_max_s`) | at most 10 s |

The cycle then repeats. A person close in front of the camera gives `VERIFY/face` (the face check
below), and a matching face gives `FOUND`. An e-stop gives `PAUSED`.

## Face check before "found you"

With `face:=true` (the default), a close person is not found straight away. The robot stays still,
says "I found someone! Look at me so I can see your face." (`search.face_prompt_clip`) and
`face_node` compares their face with the reference photo. While Marco is speaking only a match
counts; after 6 checks in a row with no face he says "Look at me, please!" (`face_reprompt_clip`). The phone app uploads that photo to
`marco_face_detection/api.py`, which saves it as `marco_face_detection/reference.jpg`.

| Result | What happens |
|---|---|
| A check matches (face distance ≤ 0.50) | `FOUND`, Marco says "found you" |
| 15 checks and no face was ever in view (they may be turned away, or too far for the detector) | The robot drives to 1 m from them, facing them (`search.face_closer_m`), and checks again, once. 9 Dec: a person 1.5 m away was rejected without a face ever being seen; at 1.2 m a face was found in about 9 s |
| 15 checks without a match (a face that does not match, or still no face after moving closer) | Not the child. Back to `SENSE/settle`. That person is not checked again for 60 s (within 1 m of where they stood), and the belief map is told "not here": its belief there drops to 5 % and camera, radar and thermal people there are left out for those 60 s |
| `face_node` does not answer within 8 s | `FOUND` anyway, logged as "WITHOUT a face check" (`search.face_unavailable_found`) |

`face_node` runs on `marco_face_detection/face_env`'s Python (it has DeepFace). It uses
`person_node`'s colour frames (`/marco/person/color`), so the RealSense is not opened twice. Each
check takes about 0.2 s on the Orin and runs at most twice a second (`face_node.rate_hz`), so 15
checks take at least 7.5 s. The reference photo is read again whenever the file changes: upload a
new one between rounds, no restart needed. The method is `face_detection.py`'s (SFace embeddings,
OpenCV face detector, cosine distance). The reference's embedding is worked out once instead of on
every check.

`scripts/run_demo.sh` starts the photo upload server itself (tmux window 5, port 8000). The phone must
be on the same Wi-Fi as the Jetson, at the address built into the APK (`API_URL` in
`marco_expo/face_detection/marco/App.tsx`); the script warns if the Jetson's address differs. When a
new photo arrives and no round is running, it sends `countdown`: `search_manager` goes to `COUNTDOWN`
and Marco counts out loud ("Ten ... One, ready or not, here I come!", `marco_audio/clips/countdown.wav`),
then the round starts. `HIDE_S` (10) sets the length (`countdown_s:=` on the launch line): `x` cancels
the countdown, `s` starts at once. `PHOTO_START=0` = only `s` starts a
round; `PHOTO=0` = no upload server. A photo in which OpenCV finds no face is refused (the phone
shows "Upload failed"), so it never starts a round. Without `run_demo.sh`, start the server by hand:

```bash
cd $REPO/marco_face_detection && face_env/bin/python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

(`face_env/bin/uvicorn` itself fails: the venv was made in `~/marco_face_detection` and moved, so its
scripts point at a python that is gone. `face_env/bin/python -m ...` works.)

`face:=false` (`FACE=0 run_demo.sh`) finds any close person, as before. In Foxglove: the
Diagnostics row "marco_search: face check" and the image topic `/marco/face/image/compressed`
(faces boxed with their distance, green = match). `ros2 topic echo /marco/face/result` shows every check.

Evidence is applied once per stop, so the same measurement is never multiplied in twice:

- **Polo bearing.** It is applied when it arrives, if the sound started while the robot was sensing.
  The microphone pose comes from TF at the sound's own timestamp.
- **Camera.** When the stop ends, people that stay within 0.5 m of each other across its frames count
  as one person; each person seen in at least 15 % of the frames (or, if none is, the one seen most)
  is applied as one update, at the median of their positions (8 Dec: it used to be the single most
  confident frame, and one stray frame could put a person in the wrong place).
  If nobody was seen, the belief inside the camera's view is halved ("nobody here"). Without that
  step the map would keep pointing at a spot that has already been checked.
- **Radar (LD2450, on by default: `radar:=false` / `RADAR=0 run_demo.sh` to leave it out).** Its frames (10 Hz) are kept only while the robot senses. When the stop ends,
  targets that stay within 0.5 m of each other across frames count as one person, and a person
  seen in at least 30 % of the frames is applied as one update (a Gaussian, 0.3 m wide). The radar
  sees every person, child or adult, so one radar person counts about 5x, less than a camera
  sighting (about 50x, `camera_floor` 0.02 since 9 Dec; 20x before, when one Polo wedge could
  outweigh the camera seeing the child). If the radar saw nobody, the belief inside its view (±60°, 0.3 to 5 m)
  keeps 70 %: a child keeping still may not show up. The radar never ends the search: `FOUND`
  is still the camera's.
- **Thermal (OAK Thermal, on by default; `thermal:=false` / `THERMAL=0 run_demo.sh` without it).** Handled like the camera: when the stop ends, the
  thermal frame with the most confident placed people is applied as one update, with a floor of 0.2
  (one thermal person counts about 5x). It counts less than the RealSense because both often see
  the same person, and the two are not independent. When the RealSense saw two people and only one
  is warm, the thermal update moves the belief to the warm one. If nothing warm was seen, the
  belief inside the thermal view (0.5 to 3.5 m) keeps 70 %. A box without RealSense depth (a
  person beyond the depth range) only has a direction: if no box had depth during the stop, the
  direction seen in at least 20 % of the frames is applied as a wedge (0.5 to 8 m, counts about 3x,
  `thermal_bearing_*`). Thermal never ends the search either.
- **Polo agreement.** A Polo bearing that no earlier Polo of the round agrees with (the two wedges
  do not cross within 30°) is applied 1.5x wider (`polo_lone_std_scale`). 9 Dec: the first bearing
  said +48°, the second −40°, and the child was at −40°. A second, agreeing bearing counts in full.

The planner reads the whole belief map, not just its peak:

| Mode | When | Goal |
|---|---|---|
| `explore` | The belief is spread out, for example after one bearing | 1.5 m towards the direction holding the most belief. The next bearing, from a new spot, crosses the first one |
| `approach` | At least 25 % of the belief lies within 0.75 m of the peak | 1.0 m short of the peak, facing it |
| `look` | Near the peak but not facing it | A short step that turns the camera onto it |
| `turn` | No evidence yet, or at the peak with nobody seen | Turn 60° on the spot (a goal with a heading on `/goto/pose`). At most 5 turns a round (the first view + 5 turns = all round), then `explore` towards the belief not yet looked at |
| `scan` | The same, with `planner.scan_turn_in_place: false` | Turn 60° and creep 0.5 m. 9 Dec: Nav2 counts a goal reached within 0.27 m, so this drove a 0.5 m hexagon back to the start (13 stops in the 21:34 run) |

Every goal is moved to the nearest cell that the Nav2 global costmap says the robot can stand in.

## Before the demo

1. **Sensor mounts.** They are given from `base_link`, the robot centre at axle height (0.11 m
   above the floor), in metres, with x forward, y left and z up. The defaults come from
   `mounting.txt` (3 Dec): camera (0.075, 0, 0.94), microphone (0, 0, 1.02)
   radar (0.14, -0.09, 0.59) facing forward, and, passed to SLAM by `scripts/run_demo.sh`, lidar (0.20, -0.06, 1.142), upside down
   (`lidar_upside_down:=true`), height and tilt fitted to the floor (see `run_demo.sh`). The microphone board faces backwards (`mic_yaw_deg` 180). Check
   it: clap 2 m in front of the robot, read `azimuth` on `/marco/audio/sound_event`; it should be
   about 0. If not, add minus that angle to `mic_yaw_deg`. A wrong yaw sends the robot the wrong way.
   For a proper check at 8 angles: `python3 marco_search/scripts/mic_direction_test.py` with the demo
   up (search not started). Stand 2 m away at each angle it asks for and clap or say "Polo"; it prints
   the constant offset, what is left after removing it, whether left and right are swapped, and the
   `MIC_YAW_DEG` to use. Results in `marco_audio/recordings/mic_test_*/`.
2. **Vosk.** For "Polo" to be recognised, Vosk and its model must be installed (marco_audio run
   sheet, section 10). Without it, launch with `any_sound:=true`, so that any sound with a
   direction counts as Polo.
3. **Camera.** The camera needs `pyrealsense2`, `ultralytics` and `opencv` for the Jetson's Python
   (`rgbd/requirements.txt`). It also needs YOLO weights. The node looks for `rgbd/scripts/yolo26n.pt`,
   then `~/marco_ws/models/yolo26n.pt`. If neither exists, Ultralytics downloads the weights, which
   needs internet.
   **TensorRT (faster YOLO).** On the Orin, YOLO takes 22 ms per frame as a TensorRT FP16 engine
   against 45 ms in PyTorch. Install TensorRT once (`rgbd/README.md`, section TensorRT). `run_demo.sh`
   uses it by default and builds the engine (`yolo26n_640_fp16.engine`, next to the weights) before
   it starts anything, if the engine is missing. That takes about 9 minutes, once. Delete the engine
   after a JetPack upgrade. `YOLO_TRT=0 run_demo.sh` runs PyTorch instead. If TensorRT fails at run
   time, `person_node` logs an error and falls back to PyTorch on the GPU.
4. **Foxglove.** Install the bridge once with `sudo apt install ros-humble-foxglove-bridge`.
5. **Build.** Build in `~/marco_ws`, where the repo is cloned into `src/jaffa`:

   ```bash
   cd ~/marco_ws && source /opt/ros/humble/setup.bash
   colcon build --symlink-install --packages-up-to marco_search marco_audio radar_publisher
   ```

   On the Jetson, `run_demo.sh` uses `~/marco_demo_ws`, built straight from this checkout:
   `colcon build --symlink-install --base-paths <repo>/marco_search <repo>/marco_search_msgs
   <repo>/marco_audio <repo>/marco_audio_msgs <repo>/radar/radar_publisher`.
6. **Radar.** The LD2450 is on the FTDI USB cable at 256000 baud and runs on its own battery.
   Check it with `python3 radar/test_ld2450_jetson.py --port /dev/serial/by-id/usb-FTDI_*` (PASS =
   about 11 frames/s). No bytes at all = flat battery or a loose wire.

   SLAM and Nav2 keep their own workspace in `slam/` (see `slam/README.md`).

## Run it on the robot

Every terminal sources both workspaces. `REPO` is wherever the jaffa repo is cloned on the
Jetson, normally `~/marco_ws/src/jaffa`:

```bash
REPO=~/marco_ws/src/jaffa
source /opt/ros/humble/setup.bash
source $REPO/slam/install/setup.bash    # p3at_real: SLAM, Nav2, goto_point.py
source ~/marco_ws/install/setup.bash    # marco_audio, marco_search
```

```bash
# Terminal 1: robot, lidar, odometry, SLAM and the run bag. Keep the robot still until
# RKO-LIO prints "Odometry map frame initialized".
ros2 run p3at_real run_slam.sh demo lidar_x:=0.20 lidar_y:=-0.06 lidar_z:=1.142 lidar_roll:=0.0297 lidar_pitch:=-0.0353 lidar_upside_down:=true   # lidar mount from mounting.txt

# Terminal 2: Nav2, once RTAB-Map is running.
ros2 launch p3at_real nav.launch.py

# Terminal 3: ears, voice, camera, belief map, search loop, goto_point and the Foxglove bridge.
ros2 launch marco_search search_demo.launch.py yolo_device:=0 yolo_trt:=true   # mounts default to mounting.txt
# yolo_trt:=true builds the engine on first use (~9 min, camera blind meanwhile); run_demo.sh builds it first.

# Start the search (or press "Start search" in Foxglove).
ros2 topic pub --once /marco/search/command std_msgs/msg/String "{data: start}"
```

| Command on `/marco/search/command` | Effect |
|---|---|
| `start` | Starts a new round, which resets the belief map. From `PAUSED` it resumes instead |
| `countdown` | Marco counts down out loud (`COUNTDOWN`, 10 s), then starts a new round. `run_demo.sh` sends it when the phone uploads a photo |
| `stop` | Cancels the goal and goes to `IDLE` (also cancels a countdown) |
| `pause` | Cancels the goal and waits for `start` |
| `reset` | Clears the belief map only |

**Safety.** The e-stop works as before: **E** in the teleop window, or
`ros2 topic pub -w 1 --once /estop std_msgs/msg/Bool "{data: true}"`. The search goes to `PAUSED`
and does not resume on its own: release the e-stop, then send `start`. Teleop still overrides Nav2
at any time. `stop` is not an e-stop. The physical stop is the last resort.

**Found.** `FOUND` fires for any person within 1.6 m in front of the camera, for two frames in a row.
Keep the audience out of the camera's way, or lower `search.found_distance_m`.

Stop everything with Ctrl-C in each terminal, then `ros2 run p3at_real stop_all.sh`. That script
now also stops the marco_search and marco_audio nodes.

## See what it is doing (Foxglove)

1. Connect Foxglove to `ws://<jetson-ip>:8765` with "Open connection" and "Foxglove WebSocket".
2. Import the layout `marco_search/foxglove/marco_search_layout.json` (Layouts, then Import from file).

| Panel | Shows |
|---|---|
| 3D | The SLAM `/map`, the belief heat map in red, the Polo bearing and its ±1σ lines in blue, people the camera saw in green, the camera's view (yellow = nobody seen), thermal people and view in magenta, radar people and view in orange, the belief peak and its label, the goal and the Nav2 plan, and a phase label above the robot. Clicking a point publishes it on `/goto/goal`, which is a manual goal |
| Image | The camera frame with YOLO boxes while sensing (green = has depth, orange = no depth) |
| Diagnostics tab | One row each for the search state (why it is doing what it does), the belief map (what it believes, and from which evidence), and the health of each input, each marked OK, WARN or ERROR |
| State Transitions | A timeline of the search phase, sensing, Marco speaking and who drives (`cmd_vel_mux`) |
| Plot | Belief peak relative to uniform, and entropy, over time |
| Log | Every decision line from `/rosout` |
| Buttons | Start search, Stop, Reset belief |

Without Foxglove, the same information is in the terminal and in these commands:

```bash
ros2 topic echo /marco/search/events      # one line per decision
ros2 topic echo /marco/search/state       # JSON: phase, reason, goal, health of every input
ros2 topic echo /marco/belief/summary     # JSON: peak, concentration, last Polo, last camera
```

`run_slam.sh`'s bag now also records the search, belief and goto topics (`slam/runs/<run>/bag`).

## Dry run without the robot

`sim_world` stands in for the robot, goto_point, Nav2's costmap, speech_node and a child who
answers Polo. Never start it while the real robot stack is running.

```bash
ros2 launch marco_search search_demo.launch.py sim:=true autostart:=true child_x:=6.3 child_y:=2.8
```

On a laptop, three runs each ended in `FOUND`. With the child behind the robot at (-1, 2.5), it took
two cycles. With the child 6.9 m away at (6.3, 2.8), it took two explore steps along the bearing,
then the camera saw the child, two approach legs followed, and the child was found 1.0 m away.

## Thermal camera (thermal_node)

`thermal:=true` starts `thermal_node`, the OAK Thermal person detector. The thermal YOLO
(Luxonis `thermal-person-detection`) runs on the camera itself. The thermal camera has no depth, so
each thermal box takes its distance from the RealSense: `person_node` publishes its depth (aligned
to colour, 320x240 in mm) on `/marco/person/depth` while `thermal_node` subscribes, and
`thermal_node` projects it into the thermal image through the calibration in
`thermal_fusion/calibration/thermal_to_color.yaml`. This is the same method as
`thermal_fusion/distance_compare.py` (`marco_search/thermal_core.py`):

1. Every thermal pixel gets the colour-frame Z of the nearest surface it sees.
2. A box's distance is the 30th percentile over the central 50 % x 60 % of the box (the nearest
   surface when a far person and the wall behind are both in it).
3. The ray from the thermal lens through the box centre is followed to that Z.

People come out on `/marco/thermal/detections` as the same `PersonDetections` message as the
camera's, **in the colour camera's optical frame**, with the RGB-D covariance model and
`source: "thermal"`. With no recent depth (person_node not running, or depth older than
`depth_max_age_s`), a person is a `BEARING` (direction only). The thermal `bbox` is in raw thermal
pixels. `/marco/thermal/image/compressed` shows the thermal image with boxes and distances.

```bash
ros2 launch marco_search search_demo.launch.py thermal:=true      # needs camera:=true (the default)
```

`thermal_node` runs on the rgbd venv's Python like `person_node` (it needs `depthai` and
`depthai-nodes`). The OAK Thermal is a network camera on the USB Ethernet adapter, at link-local
169.254.1.222. Like `person_node`, it only publishes while the robot senses
(`run_when:=sensing`). With `thermal:=true` the launch also sets `belief_node.thermal_enabled`, so
the thermal people go into the belief map (see "Evidence is applied once per stop" above), and
`search_manager` shows a `thermal_node` health row.

The first connect often logs `Thermal detector stopped: ... X_LINK_DEVICE_NOT_FOUND. Retrying in 3 s`:
the OAK reboots into the uploaded pipeline and is not back yet. It is fine once `OAK Thermal ready`
follows. If the error keeps repeating, close anything else using the camera (`distance_compare.py`)
and power-cycle it.

## Bench test: thermal or radar into the belief map (no SLAM, no driving)

Checks that a sensor's people reach the belief map, with the robot standing still and no search
loop. You open and close sensing stops by hand.

1. Start the sensors and the belief map (thermal is on by default, radar is off; `radar:=true` with it):

   ```bash
   ros2 launch marco_search search_demo.launch.py thermal:=true audio:=false goto:=false
   ```

2. Without SLAM there is no `map` frame, and belief_node drops every detection
   (`no TF map <- ...`). Stand in for SLAM with a fixed one. Stop it before starting SLAM:

   ```bash
   ros2 run tf2_ros static_transform_publisher --frame-id map --child-frame-id base_link
   ```

3. Check the wiring: `ros2 topic info /marco/thermal/detections -v` should list `thermal_node` as
   publisher and `belief_node` as subscriber (the same for `/radar/targets` and `radar_publisher`).

4. Stand 1 to 3 m in front of the robot and make one sensing stop (from the repo root):

   ```bash
   python3 marco_search/scripts/set_sensing.py true; sleep 3; python3 marco_search/scripts/set_sensing.py false
   ```

   belief_node logs one line per sensor when the stop closes:

   | Line | Meaning |
   |---|---|
   | `THERMAL: 1 person(s) at (x, y) ...`, `RADAR: 1 person(s) ...` | Applied: a person |
   | `Thermal: nobody warm ...`, `Radar: nobody in N frames ...` | Applied: "nobody here" in its view |
   | `Thermal: someone warm seen ... but never with depth` | No RealSense distance (too far, or person_node not sending depth): no update |
   | `Thermal: only N frames`, `Radar: only N frames` | The sensor's node sent (almost) nothing during the stop |
   | nothing about thermal | belief_node was started without `thermal_enabled` (launch without `thermal:=true`) |

   `ros2 topic echo /marco/belief/summary --once` shows it too: `last_sensors_used` and
   `last_thermal` / `last_radar`. Reset the map with
   `ros2 topic pub --once /marco/belief/reset std_msgs/msg/Empty "{}"`.

5. Look at it in Foxglove from a laptop over SSH: forward port 8765 (VS Code: Ports tab, Forward a
   Port), open `https://app.foxglove.dev/?ds=foxglove-websocket&ds.url=ws://localhost:8765` (the
   browser refuses `ws://<jetson-ip>` from the https page; the Foxglove desktop app does not), add a
   3D panel in frame `map` with `/marco/belief/grid`, `/marco/belief/markers` and `/radar/targets`.
   Markers: camera people green, thermal people and view magenta, radar people and view orange,
   the peak a red cylinder. One thermal or radar sighting is only ~5x uniform: make a few stops.

**No `/radar/targets` messages** (the topic exists, `ros2 topic hz` shows nothing): radar_publisher
publishes only fresh frames, so a silent radar looks like this. Since 9 Dec it warns every 10 s
("no frames from the LD2450 for N s"), the Diagnostics row "health/radar_publisher" says "running but
no frames", and `/radar/targets` is in the bag (all five demo runs on 9 Dec had no radar at all).
Usually the LD2450 is not powered: it needs its own 5 V supply, with that supply's GND joined to the
USB-UART adapter's GND and the sensor's TX on the adapter's RX. Stop radar_publisher (it holds the
port) and check the sensor alone, or watch it live in a browser (forward port 8050), from the repo root:

```bash
python3 radar/test_ld2450_jetson.py --port /dev/serial/by-id/usb-FTDI_TTL232RG-VIP_FTU7BYWY-if00-port0          # PASS = frames arrive
python3 radar/test_ld2450_jetson.py --port /dev/serial/by-id/usb-FTDI_TTL232RG-VIP_FTU7BYWY-if00-port0 --web    # http://localhost:8050
```

## Topics

| Topic | Type | From | Meaning |
|---|---|---|---|
| `/marco/search/command` | String | operator | start, stop, pause, reset |
| `/marco/search/phase` | String, latched | search_manager | IDLE, SENSE/settle, SENSE/call, SENSE/listen, SENSE/update, MOVE, VERIFY/face, FOUND, PAUSED |
| `/marco/search/state` | String JSON, latched | search_manager | phase, reason, cycle, goal, last plan, health |
| `/marco/search/events` | String | search_manager | decision log |
| `/marco/search/sensing` | Bool, latched | search_manager | true while stopped to sense |
| `/marco/search/goal`, `/marco/search/markers` | PoseStamped, MarkerArray | search_manager | goal and labels |
| `/diagnostics` | DiagnosticArray | search_manager | search, belief and health rows |
| `/goto/goal`, `/goto/cancel` | PointStamped, Empty | search_manager | goal for goto_point.py, in the map frame |
| `/marco/speech/say` | String | search_manager | "marco", "found_you" |
| `/marco/belief/probability` | marco_search_msgs/BeliefGrid | belief_node | full-precision belief map, for the planner |
| `/marco/belief/grid` | OccupancyGrid | belief_node | the same map for viewing (100 = 20x uniform) |
| `/marco/belief/estimate` | PoseWithCovarianceStamped | belief_node | peak and local covariance |
| `/marco/belief/summary` | String JSON | belief_node | numbers and what the last update used |
| `/marco/belief/markers` | MarkerArray | belief_node | bearing, people, camera view, peak |
| `/marco/belief/reset` | Empty | anyone | uniform belief |
| `/marco/belief/not_here` | PointStamped | search_manager | the person here failed the face check |
| `/marco/face/active` | Bool, latched | search_manager | true while a face check runs |
| `/marco/face/result` | String JSON | face_node | one per check: faces, match, distance, threshold |
| `/marco/face/image/compressed` | CompressedImage | face_node | the checked frame with faces and distances |
| `/marco/person/color` | Image bgr8 | person_node | raw colour frames, only during a face check, for face_node |
| `/marco/person/detections` | marco_search_msgs/PersonDetections | person_node | people in one frame, in the camera optical frame |
| `/marco/person/image/compressed` | CompressedImage | person_node | annotated frame |
| `/marco/person/depth` (+ `/camera_info`) | Image 16UC1 (mm), CameraInfo | person_node | depth aligned to colour, downsampled; only while subscribed (thermal_node) |
| `/marco/thermal/detections` | marco_search_msgs/PersonDetections | thermal_node | thermal people with RealSense distances, in the colour optical frame |
| `/marco/thermal/image/compressed` | CompressedImage | thermal_node | thermal image with boxes and distances |
| `/radar/targets` | geometry_msgs/PoseArray | radar_publisher (sim_world with `sim:=true`) | LD2450 targets in `radar_link` (x out of the sensor, y left), 10 Hz, empty when nobody is seen |

TF needed: `map → odom → base_link` (SLAM), `base_link → mic_array_link` (marco_audio launch),
`base_link → camera_link → camera_color_optical_frame` and `base_link → radar_link` (this launch).

## Settings

All the settings are in `config/search_demo.yaml`, with a comment on each. The ones most likely
to need changing:

| Setting | Default | Why change it |
|---|---|---|
| `search.move_period_s` | 10.0 | Stops to sense more or less often |
| `search.listen_s` | 3.7 | Children who answer slowly |
| `search.marco_max_calls` | 2 | How often Marco calls at one stop without a clear Polo |
| `search.marco_from_stop` | 4 | First stop of a round that calls "Marco"; earlier stops only look (1 = from the start) |
| `search.marco_every_stops` | 2 | After that, call at every Nth stop; the others only look (1 = every stop) |
| `search.look_s` | 3.0 | Camera / thermal time at a look-only stop |
| `search.found_distance_m` | 1.6 | Bystanders near the robot |
| `search.face_attempts` | 15 | Face checks before giving up on a person |
| `search.reject_forget_s` | 60.0 | How long a person whose face failed is left alone |
| `face_node.threshold` | 0.50 | Face match strictness (higher = easier match; DeepFace's own SFace value is 0.593). Launch `face_threshold:=0.55` |
| `planner.standoff_m` | 1.0 | How close Marco drives to the believed position |
| `person_node.imgsz` / `device` | 640 / `"0"` | YOLO speed (`cpu` without a GPU) |
| `person_node.tensorrt` / `half` | true / true | TensorRT FP16 engine on the GPU, about 2x faster; falls back to PyTorch (launch `yolo_trt:=false` to turn it off) |
| `thermal_node.conf` | 0.35 | Thermal YOLO confidence (lower keeps far / partly hidden people) |
| `thermal_node.depth_max_age_s` | 0.5 | How old the RealSense depth may be for a thermal distance |
| `belief_node.miss_p_detect` | 0.5 | How strongly "nobody seen" counts |
| `belief_node.accept_unclassified` | false | Launch argument `any_sound:=true` |
| `belief_node.radar_floor` | 0.2 | How much one radar person counts (lower = more) |
| `belief_node.radar_miss_p_detect` | 0.3 | How strongly "nobody on the radar" counts |
| `belief_node.thermal_floor` | 0.2 | How much one thermal person counts (lower = more) |
| `belief_node.thermal_miss_p_detect` | 0.3 | How strongly "nothing warm in view" counts |
| launch `radar`, `radar_x/y/z`, `radar_yaw_deg`, `radar_flip_x` | true, mounting.txt, 0, false | No radar (`RADAR=0` for `run_demo.sh`), a moved or upside-down sensor |

## Tests

```bash
cd $REPO/marco_search && python3 -m pytest -q test
```

These 67 checks cover Sid's grid on map-frame coordinates, Polo plus camera fusion, two-person
mixtures, the camera-miss evidence, all planner modes, free-space goal fixing, the state
machine's timing, failure handling, found and e-stop, the radar's tracks, weight and misses, and the thermal distances from RealSense
depth (thermal_core, with the real calibration), and the face check (VERIFY: match, give up after
15 checks, people ruled out and forgotten again, face_node silent; face distances; the belief's
"not here"). They need no ROS nodes.

## Not done yet

- **Thermal and RealSense people are not paired.** Each is applied as its own update, the thermal
  one at a higher floor so the same person seen by both is not counted twice in full. Sid's
  `fuse_position_observations` (gating) could pair them first, as both are in the colour optical
  frame. Thermal is untested in a full search on the robot.
- **"Nobody seen" ignores walls.** The camera-miss evidence does not ray-trace, so a child hidden
  behind furniture is only made less likely, never ruled out.
- **Mount offsets and timings are untested on the robot.** The Polo bearing's TF timing, the
  YOLO rate on the Jetson and the mount offsets have only been exercised in `sim_world`.
