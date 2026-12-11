#!/usr/bin/env python3
"""RGBD-only branch: only /marco/person/detections supplies person evidence.

Legacy sensor helpers below are inactive; there are no audio, radar or thermal subscriptions.

belief_node: Sid's child belief map (sensor_fusion.BeliefMapFilter) as a ROS 2 node.

In:
  /marco/audio/sound_event   marco_audio_msgs/SoundEvent   "Polo" bearings (audio_node)
  /marco/person/detections   marco_search_msgs/PersonDetections   people in the camera (person_node)
  /radar/targets             geometry_msgs/PoseArray        LD2450 radar targets in radar_link
                             (radar_publisher), empty when it sees nobody
  /marco/thermal/detections  marco_search_msgs/PersonDetections   people in the OAK Thermal, placed
                             with the RealSense depth, in the colour optical frame (thermal_node;
                             only with thermal_enabled)
  /marco/search/sensing      std_msgs/Bool (latched)        true while the robot stops to sense
  /marco/belief/reset        std_msgs/Empty                 back to a uniform belief (and forgets the
                             not_here spots)
  /marco/belief/not_here     geometry_msgs/PointStamped (map), from search_manager: the person
                             standing here failed the face check. The belief within not_here_radius_m
                             keeps only not_here_keep of its weight, and for not_here_forget_s camera,
                             thermal and radar people within that radius are left out (they are that person).
  TF map <- mic_array_link / camera optical frame / radar_link, at each measurement's time (SLAM provides
  map -> odom -> base_link; the launch files provide the sensor mounts).

Out:
  /marco/belief/probability  marco_search_msgs/BeliefGrid   full-precision map, for the planner
  /marco/belief/grid         nav_msgs/OccupancyGrid         the same map for Foxglove / RViz
                             (0..100 = belief / uniform, saturating at viz_ratio_max x uniform)
  /marco/belief/estimate     geometry_msgs/PoseWithCovarianceStamped   peak + local covariance
  /marco/belief/markers      visualization_msgs/MarkerArray last bearing, people, camera view, peak
  /marco/belief/summary      std_msgs/String (JSON)         numbers + what the last update used
  /marco/belief/peak_ratio, /marco/belief/entropy   std_msgs/Float32, for plots

When a sensing stop closes, radar, thermal and camera are applied in that order; the first two publish
the summary with trigger "sense_part", the camera (or, without camera evidence, an empty publish) with
"sense_closed". search_manager plans on "sense_closed" only, so it sees the whole stop (9 Dec 21:58:03:
it planned on the thermal update and missed the camera's sighting a moment later).

When evidence is applied (each observation once):
  Polo bearing   as soon as it arrives, if its sound started inside a sensing window
                 (polo_requires_sensing) - the answer to this cycle's "Marco". A bearing that no
                 earlier Polo of the round agrees with (core.bearings_agree: within polo_agree_deg,
                 from where each was heard) is widened by polo_lone_std_scale: one stray bearing
                 (a reflection) then pulls the belief less, and a second, agreeing one counts in full.
  camera         frames seen during a sensing window are kept; when the window closes ONE update
                 is made: the best frame with people (mixture of Gaussians), or, if nobody was
                 seen, "nobody here" inside the camera's view (camera_miss_likelihood).
                 Outside sensing windows, frames with people update at most every
                 camera_update_period_s (if camera_outside_sensing).
  radar          frames seen during a sensing window are kept (only then: the robot is still,
                 as in the stop-start loop); when the window closes ONE update is made: the
                 people it saw in at least radar_min_fraction of the frames (radar_tracks,
                 mixture of Gaussians, radar_floor), or, if it saw nobody, "nobody here" inside
                 its field of view (radar_miss_p_detect). Radar never ends the search: FOUND
                 stays camera-only (search_manager).
  thermal        like the camera: frames seen during a sensing window are kept; when it closes ONE
                 update is made: the best frame with placed people (mixture of Gaussians, at
                 thermal_floor: counts less than the RealSense, as both often see the same person),
                 or, if nobody warm was seen, "nobody here" inside the thermal view
                 (thermal_miss_p_detect). Boxes without depth (only a direction) make no update.
                 Boxes without depth (only a direction): if none had depth during the stop, the
                 direction seen most steadily is applied as a wedge (core.bearing_likelihood,
                 thermal_bearing_floor), between thermal_bearing_min/max_range_m.
                 Thermal never ends the search either.
"""
import array
import dataclasses
import json
import math
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Point, PointStamped, PoseArray, PoseWithCovarianceStamped
from nav_msgs.msg import MapMetaData, OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool, Empty, Float32, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from marco_search_msgs.msg import BeliefGrid, PersonDetections

from . import belief_core as core
from .fusion_imports import sf, sound_observation
from .ros_util import LATCHED, lookup_matrix, stamp_seconds


class Detection:
    """PersonDetection message -> the attribute names belief_core expects."""
    def __init__(self, msg):
        self.type = msg.type
        self.confidence = float(msg.confidence)
        self.position = np.array([msg.position.x, msg.position.y, msg.position.z])
        self.covariance = np.array(msg.covariance, dtype=float).reshape(3, 3)
        self.bearing = np.array([msg.bearing.x, msg.bearing.y, msg.bearing.z], dtype=float)
        self.bearing_std = float(msg.bearing_std)


class BeliefNode(Node):
    def __init__(self):
        super().__init__("belief_node")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.map_frame = p("map_frame", "map")
        bounds = [p("grid_min_x", -6.0), p("grid_max_x", 10.0), p("grid_min_y", -8.0), p("grid_max_y", 8.0)]
        resolution = p("resolution", 0.05)
        self.diffusion = p("diffusion", 0.01)
        self.half_life_s = p("half_life_s", 0.0)          # 0 = never forget old evidence
        self.accept_unclassified = p("accept_unclassified", False)
        self.polo_requires_sensing = p("polo_requires_sensing", True)
        self.sensing_margin_s = p("sensing_margin_s", 0.3)
        self.audio_max_reliability = p("audio_max_reliability", 0.8)
        self.polo_min_confidence = p("polo_min_confidence", 0.15)   # lowest direction confidence used
        self.polo_lone_std_scale = p("polo_lone_std_scale", 1.5)    # 1 = off
        self.polo_agree_deg = p("polo_agree_deg", 30.0)
        self.polo_agree_range_m = p("polo_agree_range_m", 8.0)
        self.polo_memory_s = p("polo_memory_s", 120.0)              # older Polos are not compared with
        self.camera_min_confidence = p("camera_min_confidence", 0.4)
        # likelihood away from the people seen (1 at a person): 0.02 = one sighting counts ~50x.
        # 0.05 (~20x) until 9 Dec: the camera kept seeing the child but a Polo wedge outweighed it and
        # the robot explored past them. 1e-6 (3 Dec) was too much the other way. See camera_likelihood.
        self.camera_floor = p("camera_floor", 0.02)
        self.camera_outside_sensing = p("camera_outside_sensing", True)
        self.camera_update_period_s = p("camera_update_period_s", 2.0)
        self.apply_misses = p("apply_misses", True)
        self.miss_p_detect = p("miss_p_detect", 0.5)
        self.miss_min_range = p("miss_min_range_m", 0.5)
        self.miss_max_range = p("miss_max_range_m", 3.5)
        self.radar_enabled = p("radar_enabled", False)
        self.radar_topic = p("radar_topic", "/radar/targets")
        self.radar_frame = p("radar_frame", "radar_link")   # used if a message has no frame_id
        self.radar_min_range = p("radar_min_range_m", 0.3)
        self.radar_max_range = p("radar_max_range_m", 5.0)  # LD2450: 6 m on paper, ghosts near the end
        self.radar_h_fov = math.radians(p("radar_h_fov_deg", 120.0))
        self.radar_cluster_radius = p("radar_cluster_radius_m", 0.5)
        self.radar_min_fraction = p("radar_min_fraction", 0.3)
        self.radar_std = p("radar_std_m", 0.3)
        self.radar_floor = p("radar_floor", 0.2)
        self.radar_apply_misses = p("radar_apply_misses", True)
        self.radar_miss_p_detect = p("radar_miss_p_detect", 0.3)
        self.radar_min_frames = p("radar_min_frames", 5)
        self.thermal_enabled = p("thermal_enabled", False)     # launch sets this from thermal:=
        self.thermal_topic = p("thermal_topic", "/marco/thermal/detections")
        self.thermal_min_confidence = p("thermal_min_confidence", 0.35)
        self.thermal_floor = p("thermal_floor", 0.2)
        self.thermal_apply_misses = p("thermal_apply_misses", True)
        self.thermal_miss_p_detect = p("thermal_miss_p_detect", 0.3)
        self.thermal_miss_max_range = p("thermal_miss_max_range_m", 3.5)
        self.thermal_min_frames = p("thermal_min_frames", 3)
        self.thermal_bearing_enabled = p("thermal_bearing_enabled", True)
        self.thermal_bearing_floor = p("thermal_bearing_floor", 0.3)
        self.thermal_bearing_min_std = math.radians(p("thermal_bearing_min_std_deg", 3.0))
        self.thermal_bearing_min_range = p("thermal_bearing_min_range_m", 0.5)
        self.thermal_bearing_max_range = p("thermal_bearing_max_range_m", 8.0)
        self.thermal_bearing_min_fraction = p("thermal_bearing_min_fraction", 0.2)
        self.not_here_radius = p("not_here_radius_m", 1.0)
        self.not_here_keep = p("not_here_keep", 0.05)
        self.not_here_forget_s = p("not_here_forget_s", 60.0)    # 0 = until the next reset
        self.summary_radius = p("summary_radius_m", 0.75)
        self.viz_ratio_max = p("viz_ratio_max", 20.0)
        self.bearing_length = p("bearing_marker_length_m", 6.0)

        core.configure(*bounds, resolution)
        self.filter = sf.BeliefMapFilter(diffusion_amount=self.diffusion)
        self.updates = 0
        self.last_update_wall = time.time()
        self.windows = []                 # [[open_s, close_s or None]] sensing windows
        self.frames = []                  # camera frames buffered during the open window
        self.radar_frames = []            # radar frames buffered during the open window
        self.thermal_frames = []          # thermal frames buffered during the open window
        self.last_radar = None
        self.last_thermal = None
        self.last_camera_update = -math.inf
        self.last_audio = None            # for markers / summary
        self.last_camera = None
        self.last_used = []
        self.not_here = []                # (x, y, when) of people ruled out by a face check (this round)
        self.polos = []                   # (mic_xy, map bearing, when) of the Polos applied this round

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.prob_pub = self.create_publisher(BeliefGrid, "/marco/belief/probability", LATCHED)
        self.grid_pub = self.create_publisher(OccupancyGrid, "/marco/belief/grid", LATCHED)
        self.estimate_pub = self.create_publisher(PoseWithCovarianceStamped, "/marco/belief/estimate", LATCHED)
        self.marker_pub = self.create_publisher(MarkerArray, "/marco/belief/markers", LATCHED)
        self.summary_pub = self.create_publisher(String, "/marco/belief/summary", LATCHED)
        self.ratio_pub = self.create_publisher(Float32, "/marco/belief/peak_ratio", 10)
        self.entropy_pub = self.create_publisher(Float32, "/marco/belief/entropy", 10)
        # rgbd_only: no non-camera subscriptions, even if other sensor nodes are running.
        self.create_subscription(PersonDetections, "/marco/person/detections", self.on_frame, 10)
        if self.radar_enabled or self.thermal_enabled:
            raise ValueError("rgbd_only does not accept radar or thermal evidence")
        self.create_subscription(Bool, "/marco/search/sensing", self.on_sensing, LATCHED)
        self.create_subscription(Empty, "/marco/belief/reset", self.on_reset, 10)
        self.create_subscription(PointStamped, "/marco/belief/not_here", self.on_not_here, 10)
        self.create_timer(5.0, lambda: self.publish("republish", [], full=False))   # keeps plots alive

        height, width = core.grid_shape()
        self.get_logger().info(
            f"Belief grid {width} x {height} cells at {resolution} m in '{self.map_frame}': "
            f"x {sf.xs[0]:.1f}..{sf.xs[-1]:.1f}, y {sf.ys[0]:.1f}..{sf.ys[-1]:.1f} m")
        self.publish("reset", [])

    # ---- helpers ------------------------------------------------------------------------------
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def in_window(self, t):
        m = self.sensing_margin_s
        return any(a - m <= t <= (b if b is not None else math.inf) + m for a, b in self.windows)

    def apply(self, trigger, used, audio=None, visual=None, radar=None):
        if self.half_life_s > 0:
            now = time.time()
            self.filter.age(max(0.0, now - self.last_update_wall), self.half_life_s)
            self.last_update_wall = now
        self.filter.update(audio=audio, visual=visual, radar=radar)
        self.updates += 1
        self.publish(trigger, used)

    # ---- inputs -------------------------------------------------------------------------------
    def on_reset(self, _msg):
        self.filter.reset()
        self.updates = 0
        self.frames.clear()
        self.radar_frames.clear()
        self.thermal_frames.clear()
        self.last_audio = self.last_camera = self.last_radar = self.last_thermal = None
        self.not_here = []
        self.polos = []
        self.get_logger().info("Belief reset to uniform")
        self.publish("reset", [])

    def on_not_here(self, msg):
        if msg.header.frame_id and msg.header.frame_id != self.map_frame:
            self.get_logger().warning(f"not_here ignored: frame {msg.header.frame_id}, expected {self.map_frame}")
            return
        xy = (float(msg.point.x), float(msg.point.y))
        self.not_here.append((xy[0], xy[1], self.now_s()))
        self.get_logger().info(f"NOT HERE: the person at ({xy[0]:.2f}, {xy[1]:.2f}) failed the face check: "
                               f"belief within {self.not_here_radius} m x {self.not_here_keep}, and people seen "
                               f"there are left out for {self.not_here_forget_s:g} s")
        self.apply("not_here", ["not_here"],
                   visual=core.not_here_likelihood(xy, self.not_here_radius, self.not_here_keep))

    def ruled_out(self):
        now, keep = self.now_s(), self.not_here_forget_s
        return [(x, y) for x, y, t in self.not_here if keep <= 0 or now - t < keep]

    def without_ruled_out(self, people):
        return core.drop_near(people, self.ruled_out(), self.not_here_radius)

    def on_sensing(self, msg):
        now = self.now_s()
        if msg.data:
            if not self.windows or self.windows[-1][1] is not None:
                self.windows.append([now, None])
                self.windows = self.windows[-20:]
                self.frames.clear()
                self.radar_frames.clear()
                self.thermal_frames.clear()
            return
        if self.windows and self.windows[-1][1] is None:
            self.windows[-1][1] = now
            self.close_window()

    def on_sound(self, event):
        stamp = Time.from_msg(event.header.stamp)
        t = stamp.nanoseconds * 1e-9
        what = event.keyword or event.type
        observation = sound_observation(event, self.accept_unclassified,     # Sid's adapter
                                        min_confidence=self.polo_min_confidence)
        if observation is None:
            # audio_node sends every sound (claps, footsteps, motors): only a rejected Polo is news
            # One call site per severity (rclpy raises ValueError if one line logs at two levels)
            text = f"Sound ignored ({what}, direction confidence {event.confidence:.2f}): not an accepted Polo"
            if event.keyword == "polo":
                self.get_logger().info(text)
            else:
                self.get_logger().debug(text)
            return
        if self.polo_requires_sensing and not self.in_window(t):
            self.get_logger().info(f"Polo ignored: it came {self.now_s() - t:.1f} s ago, outside a sensing window")
            return
        matrix, note = lookup_matrix(self.tf, self.map_frame, event.header.frame_id or "mic_array_link", stamp)
        if matrix is None:
            self.get_logger().warning(f"Polo ignored: no TF {self.map_frame} <- {event.header.frame_id}: {note}")
            return
        mic_x, mic_y, mic_yaw = core.planar_pose(matrix)
        bearing_now = core.wrap(mic_yaw + observation.bearing_rad)
        recent = [(xy, b) for xy, b, when in self.polos if self.now_s() - when <= self.polo_memory_s]
        agreed = any(core.bearings_agree(xy, b, (mic_x, mic_y), bearing_now, math.radians(self.polo_agree_deg),
                                         self.polo_agree_range_m) for xy, b in recent)
        lone = not agreed and self.polo_lone_std_scale > 1.0
        if lone:
            observation = dataclasses.replace(observation,
                                              std_rad=min(math.pi / 2, observation.std_rad * self.polo_lone_std_scale))
        likelihood, bearing = core.audio_map_likelihood(observation, (mic_x, mic_y), mic_yaw,
                                                        self.audio_max_reliability, self.polo_min_confidence)
        if likelihood is None:
            self.get_logger().info(f"Polo ignored by audio_likelihood (confidence {observation.confidence:.2f})")
            return
        self.polos.append(((mic_x, mic_y), bearing, self.now_s()))
        self.polos = self.polos[-20:]
        self.last_audio = {"mic_xy": [mic_x, mic_y], "bearing_map_rad": bearing, "lone": lone,
                           "std_rad": float(observation.std_rad), "confidence": float(observation.confidence),
                           "keyword": event.keyword, "level_db": float(event.level_db), "tf": note, "stamp": t}
        self.get_logger().info(
            f"POLO: bearing {math.degrees(bearing):+.0f} deg in map (+-{math.degrees(observation.std_rad):.0f}), "
            f"confidence {observation.confidence:.2f}, from ({mic_x:.2f}, {mic_y:.2f}) [TF {note}]"
            + (f" - no earlier Polo agrees: widened x{self.polo_lone_std_scale:g}" if lone else
               " - agrees with an earlier Polo" if recent else ""))
        self.apply("audio", ["audio"], audio=likelihood)

    def on_frame(self, msg):
        stamp = Time.from_msg(msg.header.stamp)
        t = stamp.nanoseconds * 1e-9
        matrix, note = lookup_matrix(self.tf, self.map_frame, msg.header.frame_id, stamp)
        if matrix is None:
            self.get_logger().warning(f"Camera frame ignored: no TF {self.map_frame} <- {msg.header.frame_id}: {note}",
                                      throttle_duration_sec=5.0)
            return
        people = self.without_ruled_out(core.detections_to_map([Detection(d) for d in msg.detections], matrix,
                                                               self.camera_min_confidence))
        frame = {"t": t, "people": people, "camera_xy": (matrix[0, 3], matrix[1, 3]),
                 "heading": core.optical_heading(matrix), "h_fov": float(msg.h_fov), "tf": note}
        open_window = self.windows and self.windows[-1][1] is None
        if open_window:
            self.frames.append(frame)
            self.frames = self.frames[-200:]
        elif people and self.camera_outside_sensing and t - self.last_camera_update >= self.camera_update_period_s:
            self.last_camera_update = t
            self.apply_camera(frame, "camera")

    def on_radar(self, msg):
        if not (self.windows and self.windows[-1][1] is None):
            return                        # stop-start loop: radar counts only while the robot senses
        stamp = Time.from_msg(msg.header.stamp)
        frame_id = msg.header.frame_id or self.radar_frame
        matrix, note = lookup_matrix(self.tf, self.map_frame, frame_id, stamp)
        if matrix is None:
            self.get_logger().warning(f"Radar frame ignored: no TF {self.map_frame} <- {frame_id}: {note}",
                                      throttle_duration_sec=5.0)
            return
        targets = core.radar_targets_to_map([(p.position.x, p.position.y) for p in msg.poses], matrix,
                                            self.radar_min_range, self.radar_max_range)
        x, y, heading = core.planar_pose(matrix)
        self.radar_frames.append({"targets": targets, "radar_xy": (x, y), "heading": heading, "tf": note})
        self.radar_frames = self.radar_frames[-600:]

    def on_thermal(self, msg):
        if not (self.windows and self.windows[-1][1] is None):
            return                        # thermal_node only sends while sensing anyway (run_when)
        stamp = Time.from_msg(msg.header.stamp)
        matrix, note = lookup_matrix(self.tf, self.map_frame, msg.header.frame_id, stamp)
        if matrix is None:
            self.get_logger().warning(f"Thermal frame ignored: no TF {self.map_frame} <- {msg.header.frame_id}: {note}",
                                      throttle_duration_sec=5.0)
            return
        detections = [Detection(d) for d in msg.detections]
        people = self.without_ruled_out(core.detections_to_map(detections, matrix, self.thermal_min_confidence))
        seen = sum(1 for d in detections if np.isfinite(d.confidence) and d.confidence >= self.thermal_min_confidence)
        origin = (float(matrix[0, 3]), float(matrix[1, 3]))
        bearings = []
        for d in detections:
            if d.type != "BEARING" or not np.isfinite(d.confidence) or d.confidence < self.thermal_min_confidence:
                continue
            v = matrix[:3, :3] @ d.bearing
            if np.all(np.isfinite(v)) and math.hypot(v[0], v[1]) > 1e-6:
                bearings.append((origin, math.atan2(v[1], v[0]), max(d.bearing_std, self.thermal_bearing_min_std),
                                 d.confidence))
        self.thermal_frames.append({"people": people, "seen": seen, "bearings": bearings,
                                    "camera_xy": (matrix[0, 3], matrix[1, 3]),
                                    "heading": core.optical_heading(matrix), "h_fov": float(msg.h_fov), "tf": note})
        self.thermal_frames = self.thermal_frames[-200:]

    def close_thermal_window(self):
        frames, self.thermal_frames = self.thermal_frames, []
        if not self.thermal_enabled:
            return
        if len(frames) < self.thermal_min_frames:
            self.get_logger().info(f"Thermal: only {len(frames)} frames in this stop (is thermal_node running?): "
                                   "no thermal update")
            return
        kind, frame = core.window_evidence(frames)
        if kind == "unplaced":
            self.last_thermal = None
            steady = (core.steady_bearing(frames, min_fraction=self.thermal_bearing_min_fraction)
                      if self.thermal_bearing_enabled else None)
            if steady is None:
                self.get_logger().info(f"Thermal: someone warm seen in {len(frames)} frames but never with depth "
                                       "(too far, or no RealSense depth), and no steady direction: no thermal update")
                return
            o = steady["origin_xy"]
            likelihood = core.bearing_likelihood(o, steady["angle"], steady["std"], self.thermal_bearing_min_range,
                                                 self.thermal_bearing_max_range, self.thermal_bearing_floor)
            self.last_thermal = {"people": [], "camera_xy": [float(o[0]), float(o[1])], "heading": frames[-1]["heading"],
                                 "h_fov": frames[-1]["h_fov"], "frames": len(frames), "miss": False,
                                 "bearing_rad": steady["angle"], "bearing_std_rad": steady["std"]}
            self.get_logger().info(
                f"THERMAL BEARING: someone warm at {math.degrees(steady['angle']):+.0f} deg in map "
                f"(+-{math.degrees(steady['std']):.0f}) in {steady['fraction']:.0%} of {len(frames)} frames, no depth: "
                f"wedge {self.thermal_bearing_min_range:g}-{self.thermal_bearing_max_range:g} m from "
                f"({o[0]:.2f}, {o[1]:.2f})")
            self.apply("sense_part", ["thermal_bearing"], visual=likelihood)
            return
        if kind == "people":
            likelihood = core.camera_likelihood(frame["people"], floor=self.thermal_floor)
            self.last_thermal = {"people": [[float(xy[0]), float(xy[1]), c] for xy, _, c in frame["people"]],
                                 "camera_xy": list(frame["camera_xy"]), "heading": frame["heading"],
                                 "h_fov": frame["h_fov"], "frames": len(frames), "miss": False}
            text = ", ".join(f"({xy[0]:.2f}, {xy[1]:.2f}) conf {c:.2f}" for xy, _, c in frame["people"])
            self.get_logger().info(f"THERMAL: {len(frame['people'])} person(s) at {text} "
                                   f"[{len(frames)} frames, TF {frame['tf']}]")
            self.apply("sense_part", ["thermal"], visual=likelihood)
        elif self.thermal_apply_misses:
            miss = core.camera_miss_likelihood(frame["camera_xy"], frame["heading"], frame["h_fov"],
                                               self.thermal_miss_p_detect, self.miss_min_range,
                                               self.thermal_miss_max_range)
            self.last_thermal = {"people": [], "camera_xy": list(frame["camera_xy"]), "heading": frame["heading"],
                                 "h_fov": frame["h_fov"], "frames": len(frames), "miss": True}
            self.get_logger().info(f"Thermal: nobody warm in {len(frames)} frames: lowering the belief inside "
                                   f"its view (p_detect {self.thermal_miss_p_detect})")
            self.apply("sense_part", ["thermal_miss"], visual=miss)

    def close_radar_window(self):
        frames, self.radar_frames = self.radar_frames, []
        if not self.radar_enabled:
            return
        if len(frames) < self.radar_min_frames:
            self.get_logger().info(f"Radar: only {len(frames)} frames in this stop (is radar_publisher running?): "
                                   "no radar update")
            return
        tracks = self.without_ruled_out(core.radar_tracks([f["targets"] for f in frames], self.radar_cluster_radius,
                                                          self.radar_min_fraction))
        last = frames[-1]
        self.last_radar = {"people": [[float(xy[0]), float(xy[1]), round(fr, 2)] for xy, fr in tracks],
                           "radar_xy": list(last["radar_xy"]), "heading": last["heading"],
                           "frames": len(frames), "miss": not tracks}
        if tracks:
            text = ", ".join(f"({xy[0]:.2f}, {xy[1]:.2f}) in {fr:.0%} of frames" for xy, fr in tracks)
            self.get_logger().info(f"RADAR: {len(tracks)} person(s) at {text} [{len(frames)} frames, TF {last['tf']}]")
            likelihood = core.radar_likelihood(tracks, self.radar_std, self.radar_floor)
            self.apply("sense_part", ["radar"], radar=likelihood)
        elif self.radar_apply_misses:
            miss = core.camera_miss_likelihood(last["radar_xy"], last["heading"], self.radar_h_fov,
                                               self.radar_miss_p_detect, self.radar_min_range, self.radar_max_range)
            self.get_logger().info(f"Radar: nobody in {len(frames)} frames: lowering the belief inside its view "
                                   f"(p_detect {self.radar_miss_p_detect})")
            self.apply("sense_part", ["radar_miss"], radar=miss)

    def close_window(self):
        """Apply the stop's evidence. Only the last publish says "sense_closed" (see the top)."""
        self.close_radar_window()
        self.close_thermal_window()
        frames, self.frames = self.frames, []
        if any(f["people"] for f in frames):
            steady = core.consistent_people(frames)     # people seen over the stop, not one frame
            self.last_camera_update = steady["t"]
            self.apply_camera(steady, "sense_closed")
        elif frames and self.apply_misses:
            last = frames[-1]
            miss = core.camera_miss_likelihood(last["camera_xy"], last["heading"], last["h_fov"],
                                               self.miss_p_detect, self.miss_min_range, self.miss_max_range)
            self.last_camera = {"people": [], "camera_xy": list(last["camera_xy"]), "heading": last["heading"],
                                "h_fov": last["h_fov"], "frames": len(frames), "miss": True}
            self.get_logger().info(f"Camera: nobody in view in {len(frames)} frames: lowering the belief "
                                   f"inside its view (p_detect {self.miss_p_detect})")
            self.apply("sense_closed", ["camera_miss"], visual=miss)
        else:
            if not frames:
                self.get_logger().info("Sensing window closed with no camera frames (is person_node running?)")
            self.publish("sense_closed", [])

    def apply_camera(self, frame, trigger):
        likelihood = core.camera_likelihood(frame["people"], floor=self.camera_floor)
        self.last_camera = {"people": [[float(xy[0]), float(xy[1]), c] for xy, _, c in frame["people"]],
                            "camera_xy": list(frame["camera_xy"]), "heading": frame["heading"],
                            "h_fov": frame["h_fov"], "miss": False}
        text = ", ".join(f"({xy[0]:.2f}, {xy[1]:.2f}) conf {c:.2f}" for xy, _, c in frame["people"])
        self.get_logger().info(f"CAMERA: {len(frame['people'])} person(s) at {text} [TF {frame['tf']}]")
        self.apply(trigger, ["camera"], visual=likelihood)

    # ---- outputs ------------------------------------------------------------------------------
    def publish(self, trigger, used, full=True):
        """full=False: only the small topics (summary, numbers, markers), not the two grids."""
        if used:
            self.last_used = used
        belief = self.filter.belief
        height, width = belief.shape
        stamp = self.get_clock().now().to_msg()
        ox, oy = core.grid_origin()
        info = MapMetaData()
        info.map_load_time = stamp
        info.resolution = float(sf.RESOLUTION)
        info.width, info.height = width, height
        info.origin.position.x, info.origin.position.y = ox, oy
        info.origin.orientation.w = 1.0

        prob = BeliefGrid()
        prob.header.stamp, prob.header.frame_id = stamp, self.map_frame
        if full:
            prob.info = info
            values = array.array("f")
            values.frombytes(np.ascontiguousarray(belief, dtype=np.float32).tobytes())
            prob.probability = values
            prob.update_count = self.updates
            prob.trigger = trigger
            prob.sensors_used = list(used)
            self.prob_pub.publish(prob)

            grid = OccupancyGrid()
            grid.header = prob.header
            grid.info = info
            cells = array.array("b")
            cells.frombytes(core.to_occupancy_values(belief, self.viz_ratio_max).tobytes())
            grid.data = cells
            self.grid_pub.publish(grid)

        s = core.summarise(belief, self.summary_radius)
        est = PoseWithCovarianceStamped()
        est.header = prob.header
        est.pose.pose.position.x, est.pose.pose.position.y = s["peak_xy"]
        est.pose.pose.orientation.w = 1.0
        cov = [0.0] * 36
        cov[0], cov[1], cov[6], cov[7] = s["cov_xy"][0, 0], s["cov_xy"][0, 1], s["cov_xy"][1, 0], s["cov_xy"][1, 1]
        cov[35] = math.pi ** 2
        est.pose.covariance = cov
        self.estimate_pub.publish(est)
        self.ratio_pub.publish(Float32(data=float(s["peak_ratio"])))
        self.entropy_pub.publish(Float32(data=float(s["entropy_ratio"])))

        summary = {
            "trigger": trigger, "stamp": stamp_seconds(stamp), "updates": self.updates,
            "sensors_used": used, "last_sensors_used": self.last_used,
            "peak_xy": [round(v, 2) for v in s["peak_xy"]], "peak_ratio": round(s["peak_ratio"], 2),
            "mass_near_peak": round(s["mass_near_peak"], 3), "entropy_ratio": round(s["entropy_ratio"], 3),
            "sensing": bool(self.windows and self.windows[-1][1] is None),
            "not_here": [[round(x, 2), round(y, 2)] for x, y in self.ruled_out()],
            "last_audio": None if self.last_audio is None else {
                "bearing_map_deg": round(math.degrees(self.last_audio["bearing_map_rad"]), 1),
                "std_deg": round(math.degrees(self.last_audio["std_rad"]), 1),
                "confidence": round(self.last_audio["confidence"], 2),
                "mic_xy": [round(v, 2) for v in self.last_audio["mic_xy"]], "tf": self.last_audio["tf"]},
            "last_camera": self.last_camera,
            "last_radar": self.last_radar,
            "last_thermal": self.last_thermal,
        }
        self.summary_pub.publish(String(data=json.dumps(summary)))
        self.marker_pub.publish(self.markers(prob.header, s))

    def markers(self, header, s):
        out = MarkerArray()
        clear = Marker()
        clear.header, clear.action = header, Marker.DELETEALL
        out.markers.append(clear)

        def marker(ns, kind, rgba, scale=(0.05, 0.05, 0.05)):
            m = Marker()
            m.header, m.ns, m.id, m.type, m.action = header, ns, len(out.markers), kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            out.markers.append(m)
            return m

        peak = marker("peak", Marker.CYLINDER, (1.0, 0.1, 0.1, 0.8), (0.25, 0.25, 0.6))
        peak.pose.position.x, peak.pose.position.y, peak.pose.position.z = s["peak_xy"][0], s["peak_xy"][1], 0.3
        label = marker("peak", Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0), (0.2, 0.2, 0.2))
        label.pose.position.x, label.pose.position.y, label.pose.position.z = s["peak_xy"][0], s["peak_xy"][1], 0.9
        label.text = f"child? {s['peak_ratio']:.0f}x uniform, {s['mass_near_peak']:.0%} within {self.summary_radius:g} m"

        if self.last_audio is not None:
            a = self.last_audio
            x0, y0 = a["mic_xy"]
            for k, (offset, rgba) in enumerate([(0.0, (0.2, 0.8, 1.0, 1.0)), (-a["std_rad"], (0.2, 0.8, 1.0, 0.4)),
                                                 (a["std_rad"], (0.2, 0.8, 1.0, 0.4))]):
                line = marker("polo_bearing", Marker.LINE_STRIP, rgba, (0.04 if k == 0 else 0.02, 0, 0))
                th = a["bearing_map_rad"] + offset
                line.points = [Point(x=x0, y=y0, z=0.2),
                               Point(x=x0 + self.bearing_length * math.cos(th),
                                     y=y0 + self.bearing_length * math.sin(th), z=0.2)]
            text = marker("polo_bearing", Marker.TEXT_VIEW_FACING, (0.2, 0.8, 1.0, 1.0), (0.18, 0.18, 0.18))
            th = a["bearing_map_rad"]
            text.pose.position.x, text.pose.position.y, text.pose.position.z = x0 + 1.2 * math.cos(th), y0 + 1.2 * math.sin(th), 0.5
            text.text = f"Polo {math.degrees(th):+.0f} deg (conf {a['confidence']:.2f})"

        if self.last_camera is not None:
            c = self.last_camera
            cx, cy = c["camera_xy"]
            fov = marker("camera_view", Marker.LINE_STRIP, (1.0, 0.8, 0.1, 0.8) if c["miss"] else (0.2, 1.0, 0.2, 0.8),
                         (0.03, 0, 0))
            r = self.miss_max_range
            fov.points = [Point(x=cx, y=cy, z=0.1)] + [
                Point(x=cx + r * math.cos(c["heading"] + a), y=cy + r * math.sin(c["heading"] + a), z=0.1)
                for a in np.linspace(-c["h_fov"] / 2, c["h_fov"] / 2, 9)] + [Point(x=cx, y=cy, z=0.1)]
            for x, y, conf in c["people"]:
                person = marker("camera_people", Marker.CYLINDER, (0.2, 1.0, 0.2, 0.9), (0.35, 0.35, 1.2))
                person.pose.position.x, person.pose.position.y, person.pose.position.z = x, y, 0.6
        if self.last_radar is not None:
            r = self.last_radar
            rx, ry = r["radar_xy"]
            fov = marker("radar_view", Marker.LINE_STRIP, (1.0, 0.5, 0.0, 0.5) if r["miss"] else (1.0, 0.5, 0.0, 0.9),
                         (0.03, 0, 0))
            fov.points = [Point(x=rx, y=ry, z=0.05)] + [
                Point(x=rx + self.radar_max_range * math.cos(r["heading"] + a),
                      y=ry + self.radar_max_range * math.sin(r["heading"] + a), z=0.05)
                for a in np.linspace(-self.radar_h_fov / 2, self.radar_h_fov / 2, 13)] + [Point(x=rx, y=ry, z=0.05)]
            for x, y, fraction in r["people"]:
                person = marker("radar_people", Marker.SPHERE, (1.0, 0.5, 0.0, 0.9), (0.3, 0.3, 0.3))
                person.pose.position.x, person.pose.position.y, person.pose.position.z = x, y, 0.15
        if self.last_thermal is not None:
            t = self.last_thermal
            tx, ty = t["camera_xy"]
            fov = marker("thermal_view", Marker.LINE_STRIP, (1.0, 0.2, 1.0, 0.5) if t["miss"] else (1.0, 0.2, 1.0, 0.9),
                         (0.03, 0, 0))
            r = self.thermal_miss_max_range
            fov.points = [Point(x=tx, y=ty, z=0.15)] + [
                Point(x=tx + r * math.cos(t["heading"] + a), y=ty + r * math.sin(t["heading"] + a), z=0.15)
                for a in np.linspace(-t["h_fov"] / 2, t["h_fov"] / 2, 9)] + [Point(x=tx, y=ty, z=0.15)]
            if "bearing_rad" in t:
                line = marker("thermal_bearing", Marker.LINE_STRIP, (1.0, 0.2, 1.0, 0.9), (0.04, 0, 0))
                line.points = [Point(x=tx, y=ty, z=0.25),
                               Point(x=tx + self.thermal_bearing_max_range * math.cos(t["bearing_rad"]),
                                     y=ty + self.thermal_bearing_max_range * math.sin(t["bearing_rad"]), z=0.25)]
            for x, y, conf in t["people"]:
                person = marker("thermal_people", Marker.CYLINDER, (1.0, 0.2, 1.0, 0.7), (0.25, 0.25, 1.4))
                person.pose.position.x, person.pose.position.y, person.pose.position.z = x, y, 0.7
        return out


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = BeliefNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        except (KeyboardInterrupt, Exception):    # a second Ctrl-C during shutdown
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
