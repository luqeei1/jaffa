"""Integration demo: sensors -> belief map -> search manager -> goto_point -> Nav2 -> robot.

Real robot (three terminals on the Jetson, after sourcing both workspaces):
    1.  ros2 run p3at_real run_slam.sh demo             # robot, lidar, RKO-LIO, RTAB-Map, bag
    2.  ros2 launch p3at_real nav.launch.py              # Nav2 + collision monitor
    3.  ros2 launch marco_search search_demo.launch.py   # this file
    then  ros2 topic pub --once /marco/search/command std_msgs/msg/String "{data: start}"
    (or the Start button in the Foxglove layout).

Dry run without the robot (one terminal, anywhere with ROS 2):
    ros2 launch marco_search search_demo.launch.py sim:=true autostart:=true child_x:=4 child_y:=-1.5

What this file starts:
  audio:=true    marco_audio.launch.py: audio_node (Polo + bearing), speech_node (Marco's voice),
                 static TF base_link -> mic_array_link (mic_x, mic_y, mic_z, mic_yaw_deg)
  camera:=true   person_node (RealSense + YOLO, or a simulated person with sim:=true)
  camera_tf:=true  static TF base_link -> camera_link -> camera_color_optical_frame
  thermal:=true  (default) thermal_node (OAK Thermal YOLO, distances from person_node's RealSense
                 depth), publishing /marco/thermal/detections in the colour camera frame, fused into
                 the belief map. Needs camera:=true
  radar:=true    (default) radar_publisher (LD2450 on USB,
                 /radar/targets) and static TF base_link -> radar_link (radar_x, radar_y, radar_z,
                 radar_yaw_deg). With sim:=true, sim_world fakes the radar
  face:=true     face_node: before "found you", the close person's face is compared with the
                 reference photo from the phone app (marco_face_detection/reference.jpg). No match in
                 search.face_attempts checks = not the child, search on. Runs on
                 marco_face_detection/face_env's Python (DeepFace). face:=false = found on any person
  belief_node    Sid's belief map (sensor_fusion) on Polo bearings + camera detections + thermal
                 people (+ radar targets with radar:=true)
  search_manager the stop / call Marco / sense / plan / drive loop
  goto:=true     p3at_real goto_point.py --listen: turns /goto/goal into Nav2 goals
  foxglove:=true foxglove_bridge on ws://<robot>:8765 (if installed); open
                 marco_search/foxglove/marco_search_layout.json in Foxglove
  sim:=true      sim_world instead of the robot, goto_point, speech_node and the child (no audio,
                 no goto, no real camera). Never use it while the real robot stack is running.

Measure the sensor mounts on the robot and pass them in (metres, degrees; x forward, y left, z up
from base_link, which is the robot centre at axle height).
"""
import math
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = [
    ("sim", "false", "true = dry run with sim_world instead of the robot"),
    ("params_file", "", "parameter file (empty = marco_search/config/search_demo.yaml)"),
    ("autostart", "false", "true = start searching as soon as TF and the belief map are up"),
    ("audio", "true", "start marco_audio (ears + voice)"),
    ("camera", "true", "start person_node"),
    ("thermal", "true", "start thermal_node (OAK Thermal; distances from person_node's depth, so needs camera)"),
    ("camera_tf", "true", "publish the camera mount TF from here"),
    ("radar", "true", "start radar_publisher (LD2450) and feed /radar/targets into the belief map"),
    ("radar_port", "", "radar serial port (empty = radar_publisher's default, the FTDI cable by id)"),
    ("radar_flip_x", "false", "true if the LD2450 is mounted upside down (mirrors left and right)"),
    ("face", "true", "check the close person's face against the reference photo before 'found you' (face_node)"),
    ("face_python", "auto", "face_node interpreter: auto = <repo>/marco_face_detection/face_env/bin/python if it "
     "exists (it has deepface), system = ROS's python3, or a path"),
    ("countdown_s", "", "hiding time after a photo / 'countdown' command, seconds (empty = params file, 10)"),
    ("face_threshold", "", "face_node: match = face distance <= this (empty = params file, 0.50)"),
    ("goto", "true", "start p3at_real goto_point.py --listen"),
    ("foxglove", "true", "start foxglove_bridge if it is installed"),
    ("foxglove_port", "8765", "foxglove_bridge port"),
    ("run_when", "sensing", "person_node: sensing (YOLO only while stopped) or always"),
    ("camera_python", "auto", "person_node interpreter: auto = <repo>/rgbd/.venv/bin/python if it exists "
     "(it has CUDA torch, ultralytics, pyrealsense2), system = ROS's python3, or a path"),
    ("yolo_device", "", "person_node YOLO device: empty = params file, cpu, or 0 for the Jetson GPU"),
    ("yolo_trt", "", "person_node: true = TensorRT FP16 engine (needs yolo_device:=0; built next to the weights "
     "on first use, ~9 min), false = PyTorch, empty = params file"),
    ("device", "", "marco_audio: sound device name part or index (empty = find the ReSpeaker)"),
    ("keywords", "auto", "marco_audio: auto / true / false (Vosk keyword spotting)"),
    ("polo_trigger_db", "10",
     "marco_audio: dB above the room's background a sound needs to count (audio_node's own default is 20; "
     "lower = hears quieter Polos)"),
    ("polo_kws_min_conf", "0.5",
     "marco_audio: Vosk confidence a word needs to count (audio_node's own default is 0.6; 10 Dec: a "
     "real Polo at 0.58 was dropped)"),
    ("any_sound", "false", "true = any sound with a direction counts as Polo (use when Vosk is not installed)"),
    # Defaults = mounting.txt (2026-12-03), converted to base_link (robot centre at axle height,
    # 0.11 m above the floor): mic 113 cm above the floor -> z 1.02, camera 105 cm -> z 0.94.
    ("mic_x", "0.0", "mic board position from base_link, metres forward (mounting.txt: centred)"),
    ("mic_y", "0.0", "metres left"),
    ("mic_z", "1.02", "metres up"),
    ("mic_yaw_deg", "180.0", "direction the board's USB edge faces (0 = robot front, 90 = left). "
     "mounted turned 180 deg (3 Dec). Check it: clap 2 m in front of the robot, mic_yaw_deg = minus the reported azimuth"),
    ("cam_x", "0.075", "camera position from base_link, metres forward (mounting.txt: 7.5 cm)"),
    ("cam_y", "0.0", "metres left (mounting.txt: centred)"),
    ("cam_z", "0.94", "metres up"),
    ("cam_yaw_deg", "0.0", "camera heading relative to the robot front (90 = looking left)"),
    ("cam_pitch_deg", "0.0", "camera tilt, positive = looking down"),
    # mounting.txt (2026-12-03): 14 cm forward, 9 cm right, 70 cm above the floor -> z 0.59
    ("radar_x", "0.14", "radar position from base_link, metres forward"),
    ("radar_y", "-0.09", "metres left (negative = right)"),
    ("radar_z", "0.59", "metres up"),
    ("radar_yaw_deg", "0.0", "direction the radar faces relative to the robot front (90 = left)"),
    ("child_x", "3.5", "sim only: where the simulated child hides (map frame)"),
    ("child_y", "1.5", "sim only"),
]


def _text(context, name):
    return LaunchConfiguration(name).perform(context).strip()


def _flag(context, name):
    text = _text(context, name).lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name}:={text} must be true or false")


def _number(context, name):
    try:
        return float(_text(context, name))
    except ValueError:
        raise ValueError(f"{name}:={_text(context, name)} is not a number") from None


def _have(package):
    try:
        return get_package_share_directory(package)
    except PackageNotFoundError:
        return None


def _camera_python(context, sim):
    """Interpreter for person_node, or None for the entry point's own python3."""
    choice = _text(context, "camera_python")
    if sim or choice in ("", "system"):
        return None
    if choice != "auto":
        return os.path.expanduser(choice)
    roots = [os.environ.get("JAFFA_ROOT", "")]
    # with --symlink-install this file resolves into <repo>/marco_search/launch/
    roots.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
    for root in roots:
        venv = os.path.join(os.path.expanduser(root), "rgbd", ".venv", "bin", "python") if root else ""
        if venv and os.access(venv, os.X_OK):
            return venv
    return None


def _face_python(context, sim):
    """Interpreter for face_node (needs deepface), or None for the entry point's own python3."""
    choice = _text(context, "face_python")
    if sim or choice in ("", "system"):
        return None
    if choice != "auto":
        return os.path.expanduser(choice)
    roots = [os.environ.get("JAFFA_ROOT", ""),
             os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))]
    for root in roots:
        venv = os.path.join(os.path.expanduser(root), "marco_face_detection", "face_env", "bin", "python") if root else ""
        if venv and os.access(venv, os.X_OK):
            return venv
    return None


def _setup(context):
    share = get_package_share_directory("marco_search")
    params = _text(context, "params_file") or os.path.join(share, "config", "search_demo.yaml")
    sim = _flag(context, "sim")
    out, notes = [], []

    # ---- sensor mounts ------------------------------------------------------------------------
    if _flag(context, "camera_tf"):
        out.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="camera_mount_tf",
            arguments=["--x", _text(context, "cam_x"), "--y", _text(context, "cam_y"),
                       "--z", _text(context, "cam_z"),
                       "--yaw", str(math.radians(_number(context, "cam_yaw_deg"))),
                       "--pitch", str(math.radians(_number(context, "cam_pitch_deg"))), "--roll", "0",
                       "--frame-id", "base_link", "--child-frame-id", "camera_link"]))
        # camera_link (x forward, y left, z up) -> optical (x right, y down, z forward)
        out.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="camera_optical_tf",
            arguments=["--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
                       "--frame-id", "camera_link", "--child-frame-id", "camera_color_optical_frame"]))

    radar = _flag(context, "radar")
    if radar:
        out.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="radar_mount_tf",
            arguments=["--x", _text(context, "radar_x"), "--y", _text(context, "radar_y"),
                       "--z", _text(context, "radar_z"),
                       "--yaw", str(math.radians(_number(context, "radar_yaw_deg"))),
                       "--frame-id", "base_link", "--child-frame-id", "radar_link"]))
        if not sim:
            if _have("radar_publisher") is None:
                notes.append("radar_publisher NOT FOUND: no radar (build radar/radar_publisher in this workspace)")
            else:
                radar_params = {"frame_id": "radar_link", "flip_x": _flag(context, "radar_flip_x")}
                if _text(context, "radar_port"):
                    radar_params["port"] = _text(context, "radar_port")
                out.append(Node(package="radar_publisher", executable="radar_publisher", name="radar_publisher",
                                output="screen", parameters=[radar_params]))
                notes.append("radar: LD2450 -> /radar/targets -> belief map")

    # ---- ears and voice -----------------------------------------------------------------------
    if sim:
        out.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="mic_array_tf",
            arguments=["--frame-id", "base_link", "--child-frame-id", "mic_array_link"]))
        out.append(Node(
            package="marco_search", executable="sim_world", name="sim_world", output="screen",
            parameters=[{"child_x": _number(context, "child_x"), "child_y": _number(context, "child_y"),
                         "radar": radar, "radar_x": _number(context, "radar_x"),
                         "radar_y": _number(context, "radar_y"),
                         "radar_yaw_deg": _number(context, "radar_yaw_deg")}]))
        notes.append(f"SIM: child hiding at ({_text(context, 'child_x')}, {_text(context, 'child_y')})")
    elif _flag(context, "audio"):
        audio_share = _have("marco_audio")
        if audio_share is None:
            notes.append("marco_audio NOT FOUND: no ears or voice (build it in this workspace)")
        else:
            audio_args = {"mic_x": _text(context, "mic_x"), "mic_y": _text(context, "mic_y"),
                          "mic_z": _text(context, "mic_z"), "mic_yaw_deg": _text(context, "mic_yaw_deg"),
                          "keywords": _text(context, "keywords"),
                          "trigger_db": _text(context, "polo_trigger_db"),
                          "kws_min_conf": _text(context, "polo_kws_min_conf")}
            if _text(context, "device"):
                audio_args["device"] = _text(context, "device")
            out.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(audio_share, "launch", "marco_audio.launch.py")),
                launch_arguments=audio_args.items()))

    # ---- camera, belief map, search -----------------------------------------------------------
    if _flag(context, "camera"):
        person = {"run_when": _text(context, "run_when")}
        if sim:
            person.update(source="sim", sim_person_x=_number(context, "child_x"),
                          sim_person_y=_number(context, "child_y"))
        if _text(context, "yolo_device"):
            person["device"] = _text(context, "yolo_device")
        if _text(context, "yolo_trt"):
            trt = _flag(context, "yolo_trt")
            person["tensorrt"] = trt
            if trt:
                person["half"] = True                  # the FP16 engine: same people, half the time
                notes.append("person_node: YOLO as a TensorRT FP16 engine")
        python = _camera_python(context, sim)
        if python:
            notes.append(f"person_node runs on {python}")
        out.append(Node(package="marco_search", executable="person_node", name="person_node",
                        output="screen", parameters=[params, person], prefix=python))
    thermal = False                                    # thermal_node started: belief_node uses it
    if _flag(context, "thermal"):
        if sim:
            notes.append("thermal:=true ignored with sim:=true (no simulated thermal camera)")
        elif not _flag(context, "camera"):
            notes.append("thermal:=true needs camera:=true (its distances come from person_node's depth): "
                         "thermal_node not started")
        else:
            python = _camera_python(context, sim)      # the rgbd venv also has depthai
            thermal = True
            notes.append("thermal_node: OAK Thermal -> /marco/thermal/detections (depth from person_node) "
                         "-> belief map")
            out.append(Node(package="marco_search", executable="thermal_node", name="thermal_node",
                            output="screen", parameters=[params, {"run_when": _text(context, "run_when")}],
                            prefix=python))
    face = _flag(context, "face")
    if face:
        if not _flag(context, "camera"):
            notes.append("face:=true needs camera:=true: face_node not started, any close person is found")
            face = False
        else:
            face_params = {"source": "sim" if sim else "camera"}
            if _text(context, "face_threshold"):
                face_params["threshold"] = _number(context, "face_threshold")
            python = _face_python(context, sim)
            if not sim and python is None:
                notes.append("face_node: marco_face_detection/face_env not found, running on ROS's python3 "
                             "(needs deepface there)")
            notes.append("face_node: face check before 'found you'" + (" (simulated: matches on check 3)" if sim else
                                                                      f" on {python or 'python3'}"))
            out.append(Node(package="marco_search", executable="face_node", name="face_node",
                            output="screen", parameters=[params, face_params], prefix=python))
    out.append(Node(package="marco_search", executable="belief_node", name="belief_node",
                    output="screen", parameters=[params, {"accept_unclassified": _flag(context, "any_sound"),
                                                         "radar_enabled": radar,
                                                         "thermal_enabled": thermal}]))
    out.append(Node(package="marco_search", executable="search_manager", name="search_manager",
                    output="screen", parameters=[params, {"autostart": _flag(context, "autostart"),
                                                          "accept_unclassified": _flag(context, "any_sound"),
                                                          "thermal_expected": thermal,
                                                          "radar_expected": radar,
                                                          "search.face_check": face,
                                                          **({"search.countdown_s": _number(context, "countdown_s")}
                                                             if _text(context, "countdown_s") else {})}]))

    # ---- navigation interface -----------------------------------------------------------------
    if not sim and _flag(context, "goto"):
        if _have("p3at_real") is None:
            notes.append("p3at_real NOT FOUND: goto_point.py not started (source slam/install/setup.bash too)")
        else:
            out.append(Node(package="p3at_real", executable="goto_point.py", name="goto_point",
                            output="screen", arguments=["--listen"]))

    # ---- Foxglove -----------------------------------------------------------------------------
    if _flag(context, "foxglove"):
        if _have("foxglove_bridge") is None:
            notes.append("foxglove_bridge not installed: sudo apt install ros-humble-foxglove-bridge")
        else:
            # Hide the lidar driver's raw high-rate topics from Foxglove. Its 3D panel subscribes to every
            # TFMessage topic by itself, so it pulled /unilidar/tf (~1500 msgs/s, reliable) to the laptop
            # over Wi-Fi; the bridge (low priority, busy cores) could not keep up and SLAM lost scans
            # (30 Nov: RKO-LIO's runaways followed Foxglove connecting, the one run without it was clean).
            # No panel uses these; /unilidar/cloud/deskewed and everything else stay visible.
            out.append(Node(package="foxglove_bridge", executable="foxglove_bridge", name="foxglove_bridge",
                            output="screen", parameters=[{
                                "port": int(_number(context, "foxglove_port")),
                                "topic_whitelist": ["^(?!/unilidar/(tf|imu|cloud)$).*$"],
                            }]))
            notes.append(f"Foxglove: ws://<this machine>:{_text(context, 'foxglove_port')}, layout "
                         f"{os.path.join(share, 'foxglove', 'marco_search_layout.json')}")

    summary = "marco_search demo: " + ("SIM" if sim else "robot") + " | " + " | ".join(notes or ["all parts found"])
    return [LogInfo(msg=summary)] + out


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=text) for name, default, text in ARGS]
        + [OpaqueFunction(function=_setup)])
