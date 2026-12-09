#!/usr/bin/env python3
"""search_manager: the game / search loop (state_machine.py) and the search planner (planner.py).

Every cycle: stop, call "Marco", look and listen, let the belief map update, pick a goal from the
belief map, drive towards it for at most move_period_s (10 s in search_demo.yaml), repeat, until the camera sees a
person close in front: "found you". With search.face_check, that person's face is first compared
with the reference photo (face_node, state VERIFY): a match is "found you"; no match in
search.face_attempts checks and the search goes on, ignoring that person for the rest of the round.

Talks to:
  navigation  /goto/goal (geometry_msgs/PointStamped, map frame) and /goto/cancel (Empty), read by
              p3at_real goto_point.py --listen, which runs Nav2. A goal with a heading (a turn on the
              spot, or moving closer to face someone) goes on /goto/pose (PoseStamped) instead. Results come back on /goto/status
              (JSON). The robot only ever moves through Nav2 -> collision monitor -> cmd_vel_mux.
  voice       /marco/speech/say (String clip name), /marco/speech/active (Bool) from speech_node
  sensing     /marco/search/sensing (Bool, latched): true while stopped to look and listen.
              person_node runs YOLO then; belief_node accepts that window's Polo and camera.
  belief      /marco/belief/probability (BeliefGrid), /marco/belief/reset (Empty)
  camera      /marco/person/detections (found check; the radar never triggers found)
  ears        /marco/audio/sound_event: a Polo ends the calling; none (or an unclear one) = call again
  safety      /cmd_vel_mux/active (estop -> PAUSED)
  face        /marco/face/active (Bool, latched): true while a face check runs; /marco/face/result
              (String JSON) from face_node, one per check; /marco/belief/not_here (PointStamped,
              map) after a face that did not match, so the belief map stops pointing at them
  operator    /marco/search/command (String): start | countdown | stop | pause | reset
              (countdown = hiding time, counted out loud, then start; run_demo.sh sends it when the
              phone app uploads a photo)

Shows what it is doing on (all for Foxglove):
  /marco/search/phase   String, latched: IDLE, COUNTDOWN, SENSE/settle, SENSE/call, SENSE/listen, SENSE/update,
                        MOVE, VERIFY/face, FOUND, PAUSED   (State Transitions panel)
  /marco/search/state   String JSON, latched: phase, reason, cycle, goal, last plan, health of
                        every input (TF, belief, camera, audio, speech, goto_point, Nav2 costmap)
  /marco/search/events  String: one line per decision (also in the log / rosout)
  /marco/search/goal    PoseStamped, /marco/search/markers MarkerArray: goal and a status label
  /diagnostics          diagnostic_msgs/DiagnosticArray at 2 Hz: "marco_search: search" (phase and
                        why), "marco_search: belief" (what the map believes and why) and one
                        "marco_search: health/..." line per input, each OK / WARN / ERROR
                        (Foxglove Diagnostics panels)
"""
import json
import math

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Point, PointStamped, PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool, Empty, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from marco_audio_msgs.msg import SoundEvent
from marco_search_msgs.msg import BeliefGrid, PersonDetections

from .planner import Costmap, PlannerConfig, choose_goal
from .ros_util import LATCHED, lookup_matrix, quat_from_yaw, stamp_seconds, yaw_of
from .state_machine import PHASE, SearchConfig, SearchMachine


def declare_dataclass(node, prefix, cls):
    """Declare one parameter per dataclass field (prefix.field) and build the dataclass."""
    values = {}
    for name, field in cls.__dataclass_fields__.items():
        values[name] = node.declare_parameter(f"{prefix}.{name}", field.default).value
    return cls(**values)


class SearchManager(Node):
    def __init__(self):
        super().__init__("search_manager")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.map_frame = p("map_frame", "map")
        self.base_frame = p("base_frame", "base_link")
        self.autostart = p("autostart", False)
        self.thermal_expected = p("thermal_expected", False)   # launch: thermal_node was started
        self.radar_expected = p("radar_expected", False)       # launch: radar:=true
        self.use_costmap = p("use_costmap", True)
        self.accept_unclassified = p("accept_unclassified", False)   # any_sound:=true: any sound = Polo
        self.search_cfg = declare_dataclass(self, "search", SearchConfig)
        self.planner_cfg = declare_dataclass(self, "planner", PlannerConfig)
        self.machine = SearchMachine(self.search_cfg, self.plan)

        self.belief = None                # (probability (h, w), XX, YY, stamp)
        self.costmap = None
        self.sensing = None
        self.last_seen = {}               # input name -> time last heard from
        self.pose = None
        self.last_phase = None
        self.turns_done = 0               # turn-on-the-spot goals this round (planner.scan_turns)

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.goal_pub = self.create_publisher(PointStamped, "/goto/goal", 10)
        self.pose_goal_pub = self.create_publisher(PoseStamped, "/goto/pose", 10)
        self.cancel_pub = self.create_publisher(Empty, "/goto/cancel", 10)
        self.say_pub = self.create_publisher(String, "/marco/speech/say", 10)
        self.sensing_pub = self.create_publisher(Bool, "/marco/search/sensing", LATCHED)
        self.reset_pub = self.create_publisher(Empty, "/marco/belief/reset", 10)
        self.state_pub = self.create_publisher(String, "/marco/search/state", LATCHED)
        self.phase_pub = self.create_publisher(String, "/marco/search/phase", LATCHED)
        self.events_pub = self.create_publisher(String, "/marco/search/events", 50)
        self.goal_viz_pub = self.create_publisher(PoseStamped, "/marco/search/goal", LATCHED)
        self.marker_pub = self.create_publisher(MarkerArray, "/marco/search/markers", LATCHED)
        self.diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.face_pub = self.create_publisher(Bool, "/marco/face/active", LATCHED)
        self.not_here_pub = self.create_publisher(PointStamped, "/marco/belief/not_here", 10)
        self.face_on = None
        self.last_face = None             # last /marco/face/result (dict)
        self.belief_summary = None

        self.create_subscription(String, "/marco/search/command", self.on_command, 10)
        self.create_subscription(Bool, "/marco/speech/active", self.on_speech, 10)
        self.create_subscription(BeliefGrid, "/marco/belief/probability", self.on_belief, LATCHED)
        self.create_subscription(PersonDetections, "/marco/person/detections", self.on_person, 10)
        self.create_subscription(SoundEvent, "/marco/audio/sound_event", self.on_sound, 20)
        self.create_subscription(String, "/goto/status", self.on_goto, 20)
        self.create_subscription(String, "/marco/belief/summary", self.on_summary, LATCHED)
        self.create_subscription(String, "/cmd_vel_mux/active", self.on_mux, LATCHED)
        self.create_subscription(String, "/marco/face/result", self.on_face, 10)
        if self.use_costmap:
            self.create_subscription(OccupancyGrid, "/global_costmap/costmap", self.on_costmap, 1)
        if self.radar_expected:            # only to tell a silent radar from a running one (9 Dec)
            self.create_subscription(PoseArray, "/radar/targets",
                                     lambda _m: self.last_seen.__setitem__("radar", self.now()), 10)

        self.set_sensing(False)
        self.set_face(False)
        self.create_timer(0.1, self.tick)
        self.create_timer(0.5, self.publish_state)
        self.get_logger().info(
            "Ready. Start the search with:  ros2 topic pub --once /marco/search/command "
            "std_msgs/msg/String \"{data: start}\"" + ("  (autostart is on)" if self.autostart else ""))

    # ---- helpers ------------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def robot_pose(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, Time())
        except TransformException:
            return None
        tr = t.transform
        self.last_seen["tf"] = self.now()
        return tr.translation.x, tr.translation.y, yaw_of(tr.rotation)

    def on_sound(self, event):
        keyword = event.keyword.strip().lower()
        if keyword == "polo" or (self.accept_unclassified and event.type == "sound" and not keyword):
            self.run(self.machine.on_polo(float(event.confidence), stamp_seconds(event.header.stamp), self.now()))

    def run(self, actions):
        for kind, data in actions:
            if kind == "log":
                text = data["text"]
                # One call site per severity: rclpy raises ValueError ("Logger severity cannot be
                # changed between calls") when the same line logs at two levels, which killed this
                # node at the first warning after an info line (30 Nov, "navigation blocked").
                if data["level"] == "warn":
                    self.get_logger().warning(text)
                else:
                    self.get_logger().info(text)
                self.events_pub.publish(String(data=text))
            elif kind == "cancel_goal":
                self.cancel_pub.publish(Empty())
            elif kind == "send_goal":
                self.send_goal(data)
            elif kind == "say":
                self.say_pub.publish(String(data=data["clip"]))
            elif kind == "sensing":
                self.set_sensing(data["on"])
            elif kind == "reset_belief":
                self.reset_pub.publish(Empty())
                self.turns_done = 0
            elif kind == "face":
                self.set_face(data["on"])
            elif kind == "reject_person":
                spot = PointStamped()
                spot.header.stamp, spot.header.frame_id = self.get_clock().now().to_msg(), self.map_frame
                spot.point.x, spot.point.y = float(data["x"]), float(data["y"])
                self.not_here_pub.publish(spot)
        if actions:
            self.publish_state()

    def set_sensing(self, on):
        if on != self.sensing:
            self.sensing = on
            self.sensing_pub.publish(Bool(data=on))

    def set_face(self, on):
        if on != self.face_on:
            self.face_on = on
            self.face_pub.publish(Bool(data=on))

    def send_goal(self, goal):
        viz = PoseStamped()
        viz.header.stamp, viz.header.frame_id = self.get_clock().now().to_msg(), self.map_frame
        viz.pose.position.x, viz.pose.position.y = float(goal["x"]), float(goal["y"])
        yaw = goal.get("yaw")
        if yaw is None:
            msg = PointStamped()
            msg.header = viz.header
            msg.point.x, msg.point.y = viz.pose.position.x, viz.pose.position.y
            self.goal_pub.publish(msg)
            yaw = 0.0 if self.pose is None else math.atan2(goal["y"] - self.pose[1], goal["x"] - self.pose[0])
        q = quat_from_yaw(float(yaw))
        viz.pose.orientation.x, viz.pose.orientation.y, viz.pose.orientation.z, viz.pose.orientation.w = q
        if goal.get("yaw") is not None:
            self.pose_goal_pub.publish(viz)   # goto_point: drive there and end at this heading
        self.goal_viz_pub.publish(viz)

    def plan(self, robot_pose):
        if self.belief is None:
            return None, {"reason": "no belief map yet (is belief_node running?)"}
        probability, XX, YY, _ = self.belief
        costmap = self.costmap if self.use_costmap else None
        goal, info = choose_goal(probability, XX, YY, robot_pose[:2], robot_pose[2], self.planner_cfg, costmap,
                                 turns_done=self.turns_done)
        if goal is not None and goal.mode == "turn":
            self.turns_done += 1
        if costmap is None and self.use_costmap:
            info["note"] = "no Nav2 global costmap yet: goal not checked for obstacles"
        return goal, info

    # ---- inputs -------------------------------------------------------------------------------
    def on_command(self, msg):
        self.get_logger().info(f"command: {msg.data}")
        self.run(self.machine.command(msg.data, self.now()))

    def on_speech(self, msg):
        self.last_seen["speech"] = self.now()
        self.run(self.machine.on_speech(msg.data, self.now()))

    def on_belief(self, msg):
        if not msg.probability:
            return
        h, w, res = msg.info.height, msg.info.width, msg.info.resolution
        probability = np.frombuffer(msg.probability, dtype=np.float32).astype(float).reshape(h, w)
        xs = msg.info.origin.position.x + (np.arange(w) + 0.5) * res
        ys = msg.info.origin.position.y + (np.arange(h) + 0.5) * res
        XX, YY = np.meshgrid(xs, ys)
        self.belief = (probability, XX, YY, stamp_seconds(msg.header.stamp))
        self.last_seen["belief"] = self.now()
        self.run(self.machine.on_belief(msg.trigger, stamp_seconds(msg.header.stamp), self.now()))

    def on_person(self, msg):
        self.last_seen["camera"] = self.now()
        # Map positions: to skip people already ruled out, and to remember where a checked one stood.
        matrix, _ = lookup_matrix(self.tf, self.map_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp))
        best = None
        for d in msg.detections:
            if d.type != "POSITION" or d.confidence < self.search_cfg.found_confidence:
                continue
            distance = math.hypot(d.position.x, d.position.z)      # optical: x right, z forward
            xy = None
            if matrix is not None:
                p = matrix @ np.array([d.position.x, d.position.y, d.position.z, 1.0])
                xy = (float(p[0]), float(p[1]))
            if self.machine.is_rejected(xy, self.now()):
                continue                   # their face already failed this round
            if best is None or distance < best[0]:
                best = (distance, d.confidence, xy)
        close = best is not None and best[0] <= self.search_cfg.found_distance_m
        distance, confidence, xy = best if best else (math.inf, 0.0, None)
        self.run(self.machine.on_person(close, distance, confidence, self.now(), xy))

    def on_face(self, msg):
        self.last_seen["face"] = self.now()
        try:
            result = json.loads(msg.data)
        except ValueError:
            return
        self.last_face = result
        distance = result.get("distance")
        self.run(self.machine.on_face(bool(result.get("match")), int(result.get("faces") or 0),
                                      None if distance is None else float(distance), self.now()))

    def on_goto(self, msg):
        self.last_seen["goto"] = self.now()
        try:
            status = json.loads(msg.data)
        except ValueError:
            return
        goal = status.get("goal")
        self.run(self.machine.on_goal_status(status.get("state", ""), goal, status.get("message", ""), self.now()))

    def on_summary(self, msg):
        try:
            self.belief_summary = json.loads(msg.data)
        except ValueError:
            pass

    def on_mux(self, msg):
        self.last_seen["mux"] = self.now()
        self.run(self.machine.on_mux(msg.data, self.now()))

    def on_costmap(self, msg):
        data = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.costmap = Costmap(msg.info.origin.position.x, msg.info.origin.position.y, msg.info.resolution, data)
        self.last_seen["costmap"] = self.now()

    # ---- time ---------------------------------------------------------------------------------
    def tick(self):
        self.pose = self.robot_pose()
        if self.autostart and self.pose is not None and self.belief is not None:
            self.autostart = False
            self.run(self.machine.command("start", self.now()))
        self.run(self.machine.tick(self.now(), self.pose))

    def health(self):
        now = self.now()

        def age(name):
            t = self.last_seen.get(name)
            return None if t is None else round(now - t, 1)
        return {
            "tf_map_to_base": self.pose is not None,
            "belief_node": self.count_publishers("/marco/belief/probability") > 0,
            "goto_point_listening": self.count_subscribers("/goto/goal") > 0,
            "speech_node": self.count_publishers("/marco/speech/active") > 0,
            "audio_node": self.count_publishers("/marco/audio/sound_event") > 0,
            "person_node": self.count_publishers("/marco/person/detections") > 0,
            "radar_publisher": self.count_publishers("/radar/targets") > 0,
            "radar_frame_age_s": age("radar"),
            "thermal_node": self.count_publishers("/marco/thermal/detections") > 0,
            "face_node": self.count_publishers("/marco/face/result") > 0,
            "nav2_costmap_age_s": age("costmap"),
            "camera_frame_age_s": age("camera"),
            "belief_age_s": age("belief"),
            "cmd_vel_mux_seen": "mux" in self.last_seen,
        }

    def publish_state(self):
        now = self.now()
        snap = self.machine.snapshot(now)
        snap["robot"] = None if self.pose is None else [round(self.pose[0], 2), round(self.pose[1], 2),
                                                         round(math.degrees(self.pose[2]), 0)]
        snap["sensing"] = self.sensing
        snap["health"] = self.health()
        self.state_pub.publish(String(data=json.dumps(snap)))
        phase = PHASE[self.machine.state]
        if phase != self.last_phase:
            self.last_phase = phase
            self.phase_pub.publish(String(data=phase))
        self.publish_markers(snap)
        self.publish_diagnostics(snap)

    def publish_diagnostics(self, snap):
        OK, WARN, ERROR = DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR

        def status(name, level, message, values=()):
            st = DiagnosticStatus()
            st.level, st.name, st.hardware_id, st.message = level, f"marco_search: {name}", "marco", message
            st.values = [KeyValue(key=k, value=str(v)) for k, v in values]
            return st

        out = DiagnosticArray()
        out.header.stamp = self.get_clock().now().to_msg()
        goal = snap["goal"]
        plan = snap.get("last_plan") or {}
        out.status.append(status(
            "search", WARN if snap["state"] == "PAUSED" else OK, f"{snap['phase']}: {snap['reason']}", [
                ("phase", snap["phase"]), ("cycle", snap["cycle"]), ("time in phase (s)", snap["in_state_s"]),
                ("robot (x, y, heading deg)", snap["robot"]), ("sensing", snap["sensing"]),
                ("Marco calls at this stop", f"{snap['marco_calls']}/{self.search_cfg.marco_max_calls}"),
                ("best Polo at this stop", "-" if snap["best_polo"] is None else f"{snap['best_polo']:.2f}"),
                ("goal", None if goal is None else f"{goal['xy']} {goal['mode']}"
                 + ("" if goal["acknowledged"] else " (waiting for goto_point)")),
                ("last plan", plan.get("mode", "-") + ": " + str(plan.get("reason", "-"))),
                ("navigation failures in a row", snap["failures"]), ("e-stop", snap["estop"]),
                ("found", snap["found"])]))
        if self.search_cfg.face_check:
            face, last = snap.get("face"), self.last_face or {}
            out.status.append(status(
                "face check", OK, (f"checking: {face['checks']}/{face['of']} checks, best distance "
                                   f"{face['best_distance']}" if face else "waiting for a close person"), [
                    ("people ruled out this round (map xy)", snap["rejected"] or "-"),
                    ("last check", "-" if not last else
                     f"{last.get('faces')} face(s), distance {last.get('distance')}, "
                     f"{'MATCH' if last.get('match') else 'no match'}"
                     + (f" [{last['error']}]" if last.get("error") else "")),
                    ("match threshold", last.get("threshold", "-"))]))
        b = self.belief_summary
        if b is None:
            out.status.append(status("belief", WARN, "no belief map yet"))
        else:
            audio, camera, radar = b.get("last_audio"), b.get("last_camera"), b.get("last_radar")
            thermal = b.get("last_thermal")
            out.status.append(status(
                "belief", OK, f"peak {b['peak_xy']} = {b['peak_ratio']:.1f}x uniform, "
                              f"{b['mass_near_peak']:.0%} of belief near it", [
                    ("updates since reset", b["updates"]), ("last evidence", ", ".join(b["last_sensors_used"]) or "-"),
                    ("entropy (1 = no information)", b["entropy_ratio"]),
                    ("last Polo", "-" if audio is None else
                     f"{audio['bearing_map_deg']:+.0f} deg map (+-{audio['std_deg']:.0f}), "
                     f"conf {audio['confidence']:.2f}, from {audio['mic_xy']}"),
                    ("last camera", "-" if camera is None else
                     ("nobody in view" if camera.get("miss") else
                      f"{len(camera['people'])} person(s): {[p[:2] for p in camera['people']]}")),
                    ("last radar", "-" if radar is None else
                     (f"nobody in {radar['frames']} frames" if radar.get("miss") else
                      f"{len(radar['people'])} person(s): {[p[:2] for p in radar['people']]}")),
                    ("last thermal", "-" if thermal is None else
                     (f"nobody warm in {thermal['frames']} frames" if thermal.get("miss") else
                      f"{len(thermal['people'])} person(s): {[p[:2] for p in thermal['people']]}"))]))
        h = snap["health"]

        def health(name, ok, good, bad, level=ERROR):
            out.status.append(status(f"health/{name}", OK if ok else level, good if ok else bad))
        health("TF map->base_link", h["tf_map_to_base"], "robot pose available",
               "no robot pose: is SLAM (run_slam.sh) running?")
        health("belief_node", h["belief_node"], "running", "not running")
        health("goto_point", h["goto_point_listening"], "listening on /goto/goal",
               "nobody listens on /goto/goal: start goto_point.py --listen (and nav.launch.py)")
        age = h["nav2_costmap_age_s"]
        health("Nav2 global costmap", age is not None, f"received {age} s ago",
               "no /global_costmap/costmap: is nav.launch.py running?", WARN)
        health("speech_node", h["speech_node"], "running", "not running: Marco cannot speak", WARN)
        health("audio_node", h["audio_node"], "running", "not running: no Polo bearings", WARN)
        cam = h["camera_frame_age_s"]
        health("person_node", h["person_node"], "running" + ("" if cam is None else f", last frame {cam} s ago"),
               "not running: no camera evidence and no 'found'", WARN)
        if self.radar_expected or h["radar_publisher"]:
            radar_age = h["radar_frame_age_s"]
            if not h["radar_publisher"]:
                health("radar_publisher", False, "", "not running: no radar evidence (is the LD2450 plugged in?)",
                       WARN)
            else:   # 9 Dec: running all evening, port open, 0 frames: the sensor sent nothing
                health("radar_publisher", radar_age is not None and radar_age < 3.0,
                       f"running, last frame {radar_age} s ago",
                       "running but no frames " + ("ever" if radar_age is None else f"for {radar_age} s")
                       + ": the LD2450 sends nothing (its battery? TX/RX/GND wires?)", WARN)
        if self.search_cfg.face_check:
            health("face_node", h["face_node"], "running",
                   "not running: a close person is found WITHOUT a face check" if self.search_cfg.face_unavailable_found
                   else "not running: nobody can be found", ERROR)
        if self.thermal_expected or h["thermal_node"]:
            health("thermal_node", h["thermal_node"], "running",
                   "not running: no thermal evidence (is the OAK Thermal on enx00e04c681191?)", WARN)
        health("cmd_vel_mux", h["cmd_vel_mux_seen"], "seen", "no /cmd_vel_mux/active: is robot.launch.py up?", WARN)
        self.diag_pub.publish(out)

    def publish_markers(self, snap):
        out = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        clear = Marker()
        clear.header.frame_id, clear.header.stamp, clear.action = self.map_frame, stamp, Marker.DELETEALL
        out.markers.append(clear)
        if self.pose is not None:
            label = Marker()
            label.header.frame_id, label.header.stamp = self.map_frame, stamp
            label.ns, label.id, label.type, label.action = "state", 1, Marker.TEXT_VIEW_FACING, Marker.ADD
            label.pose.position.x, label.pose.position.y, label.pose.position.z = self.pose[0], self.pose[1], 1.2
            label.pose.orientation.w = 1.0
            label.scale.z = 0.22
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = f"{snap['phase']} (cycle {snap['cycle']})"
            out.markers.append(label)
        goal = snap.get("goal")
        if goal is not None:
            gx, gy = goal["xy"]
            sphere = Marker()
            sphere.header.frame_id, sphere.header.stamp = self.map_frame, stamp
            sphere.ns, sphere.id, sphere.type, sphere.action = "goal", 2, Marker.SPHERE, Marker.ADD
            sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z = gx, gy, 0.15
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.3
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 1.0, 0.0, 1.0, 0.9
            out.markers.append(sphere)
            if self.pose is not None:
                line = Marker()
                line.header.frame_id, line.header.stamp = self.map_frame, stamp
                line.ns, line.id, line.type, line.action = "goal", 3, Marker.LINE_STRIP, Marker.ADD
                line.pose.orientation.w = 1.0
                line.scale.x = 0.03
                line.color.r, line.color.g, line.color.b, line.color.a = 1.0, 0.0, 1.0, 0.6
                line.points = [Point(x=self.pose[0], y=self.pose[1], z=0.15), Point(x=gx, y=gy, z=0.15)]
                out.markers.append(line)
            text = Marker()
            text.header.frame_id, text.header.stamp = self.map_frame, stamp
            text.ns, text.id, text.type, text.action = "goal", 4, Marker.TEXT_VIEW_FACING, Marker.ADD
            text.pose.position.x, text.pose.position.y, text.pose.position.z = gx, gy, 0.5
            text.pose.orientation.w = 1.0
            text.scale.z = 0.18
            text.color.r, text.color.g, text.color.b, text.color.a = 1.0, 0.6, 1.0, 1.0
            text.text = goal["mode"]
            out.markers.append(text)
        self.marker_pub.publish(out)

    def close(self):
        if self.machine.state in ("MOVE",):
            self.cancel_pub.publish(Empty())
        self.set_sensing(False)
        self.set_face(False)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SearchManager()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.close()
                node.destroy_node()
        except (KeyboardInterrupt, Exception):    # a second Ctrl-C during shutdown
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
