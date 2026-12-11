# Marco – Autonomous Hide-and-Seek Robot

## Overview

Marco is a Human-Centred Robotics project by Team Jaffa at Imperial College London.
It is a mobile, autonomous hide-and-seek robot built on a Pioneer 3-AT platform.

Marco combines:

- Autonomous navigation and SLAM
- RGB-D person detection
- Optional thermal person detection
- Direction-aware ReSpeaker microphone input
- LD2450 radar observations
- Probabilistic belief-map sensor fusion
- A search state machine that calls "Marco", listens for "Polo", and investigates likely hiding places
- Optional face verification
- Nav2 collision avoidance and teleoperation
- Gazebo and ROS 2 simulation support

This repository contains the software, configurations, test utilities, experimental
recordings, analysis outputs, documentation, and results needed to understand,
reproduce, and extend the project.

---

## Project Aim

Marco investigates whether a robot can locate a child during a hide-and-seek game
by combining several imperfect sensor modalities:

- Vision narrows the location of visible people
- Audio provides a bearing to a recognised "Polo" response
- Radar supplies short-range motion or target observations
- Thermal sensing provides an additional warm-person cue
- SLAM and Nav2 provide a map, position, costmap, and safe navigation
- Sensor fusion combines the evidence into a probabilistic search map

The system is intended to move towards likely hiding locations, stop to take new
measurements, and finish with a close-person/face-match check.

---

## Repository Contents

### Software

- [`marco_search/`](marco_search/) — main ROS 2 integration package for the belief map,
  RGB-D and thermal nodes, search state machine, planner, and Foxglove views
- [`sensor_fusion/`](sensor_fusion/) — belief-map and observation fusion implementation
- [`marco_audio/`](marco_audio/) — ReSpeaker microphone processing, direction finding,
  keyword recognition, and speech playback
- [`rgbd/`](rgbd/) — RealSense and YOLO person detection and 3D localisation
- [`thermal/`](thermal/) — thermal capture and YOLO-based detection
- [`thermal_fusion/`](thermal_fusion/) — thermal/RGB calibration and depth projection
- [`radar/`](radar/) — HLK-LD2450 radar driver and ROS 2 publisher
- [`slam/`](slam/) — P2OS base, lidar, odometry, SLAM, Nav2, teleoperation, and safety workspace
- [`simulator/`](simulator/) — Gazebo Pioneer 3-AT package and odometry benchmarks
- [`motion_control/`](motion_control/) — MPPI tuning and motion-control experiments
- [`marco_face_detection/`](marco_face_detection/) — OpenCV/DeepFace reference-photo verification prototype
- [`marco_expo/`](marco_expo/) — Expo/React-Native presentation app and face-camera prototype
- [`marco_search_msgs/`](marco_search_msgs/) and [`marco_audio_msgs/`](marco_audio_msgs/) —
  custom ROS 2 message definitions
- [`multimodal_belief_live.py`](multimodal_belief_live.py) — standalone prototype
  combining RGB-D position observations and Polo bearings

### Hardware and Schematics

The recorded physical information is:

- [`mounting.txt`](mounting.txt) — measured sensor positions
- [`marco_audio/angle_guide.pdf`](marco_audio/angle_guide.pdf) — printed angle guide
  used for microphone calibration
- [`marco_search/launch/search_demo.launch.py`](marco_search/launch/search_demo.launch.py) —
  mount coordinates and TF defaults
- [`slam/src/p3at_real/`](slam/src/p3at_real/) — lidar and robot mount transforms,
  launch files, patches, and safety configuration

### Datasheets

Relevant component information is documented in the subsystem READMEs and package metadata:

- [Audio hardware and firmware](marco_audio/README.md)
- [RGB-D camera setup](rgbd/README.md)
- [Thermal/RGB setup](thermal_fusion/README.md)
- [SLAM and lidar setup](slam/README.md)

### Experimental Results

- [`marco_audio/recordings/`](marco_audio/recordings/) — clap recordings,
  direction-test sessions, CSV results, summaries, and plots
- [`marco_audio/sim/`](marco_audio/sim/) — acoustic simulations, benchmarks,
  tuning outputs, and figures
- [`motion_control/rosbags/`](motion_control/rosbags/) — MPPI test rosbags
- [`motion_control/figures/`](motion_control/figures/) — MPPI scenario and
  trajectory figures
- [`motion_control/videos/`](motion_control/videos/) — final MPPI demonstration videos
- [`results/`](results/) — dated integration-run logs, maps, trajectories,
  navigation goals, face-node logs, and resource measurements
- [`slam/runs/README.md`](slam/runs/README.md) — run-folder format and expected outputs
- [`NAV_DIAGNOSIS_2026-12-08.md`](NAV_DIAGNOSIS_2026-12-08.md) — navigation
  diagnosis for the 8 December 2026 run

### Supplementary Figures

- [`marco_audio/Figure_1.png`](marco_audio/Figure_1.png)
- [`marco_audio/Figure_1_v2.png`](marco_audio/Figure_1_v2.png)
- [`marco_audio/recordings/`](marco_audio/recordings/)
- [`marco_audio/sim/out/`](marco_audio/sim/out/)
- [`motion_control/figures/`](motion_control/figures/)
- [`marco_search/foxglove/`](marco_search/foxglove/) — visualisation layouts

### Documentation

- [Integration demo run sheet](marco_search/README.md)
- [Audio run sheet](marco_audio/docs/JETSON_RUNSHEET.md)
- [SLAM and Nav2 guide](slam/README.md)
- [Gazebo simulator guide](simulator/README.md)
- [RGB-D guide](rgbd/README.md)
- [Thermal fusion guide](thermal_fusion/README.md)
- [MPPI motion-control report](motion_control/README.md)
- [10 December integration results](results/2026-12-10/README.md)
- [Mount measurements](mounting.txt)
- [Original state-machine design](states.md)

---

## System Architecture

<p align="center">
  <img src="figures/software_architecture.png" width="450"
       alt="Software architecture diagram for the Marco robot"/>
  <br/>
  <em>Software architecture of the Marco robot.</em>
</p>

```mermaid
flowchart LR
    Audio["ReSpeaker<br/>Marco / Polo"] --> Fusion["Belief Map"]
    Camera["RealSense RGB-D<br/>Person detection"] --> Fusion
    Radar["LD2450 radar"] --> Fusion
    Thermal["Thermal camera"] -.-> Fusion
    Face["Face verification"] -.-> Manager
    Fusion --> Manager["Search state machine"]
    Manager --> Planner["Reachable goal"]
    SLAM["SLAM / map / TF"] --> Fusion
    Costmap["Nav2 costmap"] --> Planner
    Planner --> Navigation["Nav2 + collision monitor"]
    Navigation --> Base["Pioneer 3-AT"]
```

The image shows the current on-board ROS 2 nodes, sensor inputs, data flow,
navigation path, and operator interfaces. The Mermaid diagram below is a
simplified overview of the same system.

---

## Features

### Search and Sensor Fusion

- Periodically stops and resets navigation for a sensing stop
- Calls "Marco" and listens for "Polo"
- Adds camera, audio, radar, and optional thermal evidence to a probability grid
- Uses the full belief map to select explore, approach, look, or scan goals
- Moves candidate goals onto cells that Nav2 considers safe

### RGB-D Vision

- Streams colour and aligned depth from a RealSense camera
- Runs YOLO person detection
- Converts person boxes into 3D or bearing-only observations
- Publishes detections and depth for the search and thermal nodes

### Audio

- Uses the ReSpeaker XVF3800 microphone array
- Calculates sound direction with GCC-PHAT and SRP-PHAT methods
- Recognises "Marco" and "Polo" with Vosk where installed
- Plays voice clips through the microphone-board audio output

### Radar and Thermal

- Publishes LD2450 targets over serial for radar evidence
- Optionally adds OAK Thermal detections to the belief map
- Uses RealSense depth to associate thermal detections with the RGB-D camera frame

### SLAM and Navigation

- Supports P2OS wheel odometry, RKO-LIO, and RTAB-Map
- Uses Nav2 for path planning and local control
- Uses MPPI or the repository's tested MPPI/real-robot configuration
- Uses a shared velocity mux, collision monitor, and latchable e-stop

### Simulation

- Provides Gazebo worlds and a simulated Pioneer 3-AT
- Supports a dry-run hide-and-seek world with `sim:=true`
- Supports route recording, replay, odometry scoring, and MPPI testing

---

## Team Contributions

| Name | Contribution |
|---|---|
| Ahmad Wahab | ReSpeaker audio capture, direction finding, keyword spotting, speech playback, and audio ROS 2 messages |
| Sara Denti | Nav2 MPPI controller configuration, tuning, real-robot adaptation, and motion-control results |
| Aadin Patel | Radar integration, LD2450 ROS 2 publisher, simulator, integration, and repository-level subsystem work |
| Ayush Nayee | SLAM and robot bring-up work |
| Achira Waduge | RGB-D and sensor-fusion development |
| Sid Mishra | Sensor-fusion development and integration |
| Krish Jindal | Thermal detection, RGB/thermal calibration, and RGB-D person detection |
| Akarsh Gopalam | Face-detection algorithm, app, and game logic |
| Dillon Jayasinghe | Radar sensor integration |
| Jennifer Emezie | Hardware design |

Some names and roles are only stated in project documentation or Git history.
Subsystem owners should confirm this table against the submitted report before
handing the repository to a future team.

---

## Prerequisites

### Real robot

- Ubuntu 22.04
- ROS 2 Humble
- NVIDIA Jetson on the robot
- Pioneer 3-AT, P2OS driver, and Unitree L2 lidar
- RealSense camera
- ReSpeaker XVF3800 microphone array
- LD2450 radar
- Optional OAK Thermal camera
- A laptop or workstation on the same network

### Simulation

- Ubuntu 22.04
- ROS 2 Humble
- Gazebo Fortress
- Nav2 and the package dependencies listed in [`simulator/README.md`](simulator/README.md)

### Build environment

From the repository root on the Jetson:

```bash
git submodule update --init --recursive
source /opt/ros/humble/setup.bash
```

See the subsystem READMEs for Python virtual environments, TensorRT, Vosk,
RealSense, Gazebo, and optional camera packages.

---

## How to Run

### 1. Simulated search demo

The dry run replaces the robot, sensors, and navigation hardware with
`sim_world`:

```bash
source /opt/ros/humble/setup.bash
ros2 launch marco_search search_demo.launch.py \
  sim:=true autostart:=true child_x:=4 child_y:=-1.5
```

For launch arguments and simulated-sensor behaviour, see
[`marco_search/README.md`](marco_search/README.md).

### 2. Gazebo Pioneer 3-AT simulation

After building `p3at_sim` and sourcing the workspace:

```bash
source /opt/ros/humble/setup.bash
source ~/hcr_ws/install/setup.bash
ros2 launch p3at_sim sim.launch.py world:=office
```

Drive the robot:

```bash
ros2 run p3at_sim wasd_teleop.py
```

Full world, sensor, route, replay, and benchmark options are in
[`simulator/README.md`](simulator/README.md).

### 3. Build the Jetson integration packages

```bash
cd ~/marco_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install \
  --packages-up-to marco_search marco_audio radar_publisher
source install/setup.bash
```

Build the SLAM/Nav2 workspace separately as described in
[`slam/README.md`](slam/README.md).

### 4. Start the real-robot demo

Use separate terminals and source both workspaces.

Terminal 1 — robot, lidar, odometry, SLAM, and recording:

```bash
source /opt/ros/humble/setup.bash
source ~/marco_ws/src/jaffa/slam/install/setup.bash
source ~/marco_ws/install/setup.bash
ros2 run p3at_real run_slam.sh demo
```

Terminal 2 — Nav2:

```bash
source /opt/ros/humble/setup.bash
source ~/marco_ws/src/jaffa/slam/install/setup.bash
source ~/marco_ws/install/setup.bash
ros2 launch p3at_real nav.launch.py
```

Terminal 3 — ears, voice, camera, belief map, search loop, and Foxglove:

```bash
source /opt/ros/humble/setup.bash
source ~/marco_ws/src/jaffa/slam/install/setup.bash
source ~/marco_ws/install/setup.bash
ros2 launch marco_search search_demo.launch.py \
  yolo_device:=0 yolo_trt:=true
```

The repository also provides one-button Jetson startup:

```bash
marco_search/scripts/run_demo.sh
```

Read [`marco_search/scripts/run_demo.sh`](marco_search/scripts/run_demo.sh)
before first use because it manages tmux sessions, CPU isolation, TensorRT,
SLAM, Nav2, logs, and process cleanup.

### 5. Start the search

```bash
ros2 topic pub --once /marco/search/command \
  std_msgs/msg/String "{data: start}"
```

Available commands include `start`, `stop`, `pause`, and `reset`.

---

## Using the System

### Foxglove visualisation

Install the bridge on the Jetson:

```bash
sudo apt install ros-humble-foxglove-bridge
```

Connect Foxglove to:

```text
ws://<jetson-ip>:8765
```

Import [`marco_search/foxglove/marco_search_layout.json`](marco_search/foxglove/marco_search_layout.json).
The layout shows the belief map, Polo bearings, camera/thermal/radar evidence,
Nav2 plan, search state, and diagnostics.

### Safety

> [!WARNING]
> Keep the robot in a clear area and have immediate access to the physical stop.

Engage the e-stop:

```bash
ros2 topic pub -w 1 --once /estop std_msgs/msg/Bool "{data: true}"
```

Release the e-stop:

```bash
ros2 topic pub -w 1 --once /estop std_msgs/msg/Bool "{data: false}"
```

Stop the complete SLAM/navigation process tree:

```bash
ros2 run p3at_real stop_all.sh
```

Teleoperation always overrides Nav2. `stop` cancels the search but is not a
replacement for the physical or latched e-stop.

---

## Tests

Subsystem tests use pytest and do not require every hardware device:

```bash
python -m pytest marco_search/test marco_audio/test rgbd/tests \
  thermal_fusion/test_*.py thermal/test_*.py -q
```

Run subsystem tests in the environment described by its README. ROS packages
should additionally be tested with `colcon test` from the workspace containing
the package.

---

## Handover Checklist

Before relying on or extending this repository:

- [ ] Initialise the SLAM submodules:
      `git submodule update --init --recursive`
- [ ] Confirm the physical mounts against [`mounting.txt`](mounting.txt)
- [ ] Recalibrate the lidar, camera, microphone, thermal, and radar after moving hardware
- [ ] Confirm the Jetson ROS/Python environment and rebuild TensorRT engines for the
      exact Jetson/TensorRT version
- [ ] Test Vosk, the microphone firmware, and ReSpeaker channels on the robot
- [ ] Re-run the subsystem tests and the most relevant integration runs
- [ ] Archive new CAD, schematics, datasheets, figures, datasets, videos, bags,
      maps, and reports in Git
- [ ] Remove or clearly label generated `build/`, `install/`, `log/`, and local run artifacts
- [ ] Update team responsibilities if the submitted report differs from Git history
