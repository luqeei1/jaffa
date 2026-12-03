#!/usr/bin/env python3
"""thermal_node: the OAK Thermal person detector, with distances from the RealSense depth, as a ROS 2 node.

The thermal camera has no depth. Each thermal YOLO box (Luxonis thermal-person-detection, running on
the camera) takes its distance from person_node's RealSense depth, projected into the thermal image
through the thermal_fusion calibration (the same method as thermal_fusion/distance_compare.py; see
thermal_core.py). The people come out in the COLOUR camera's optical frame with the RGB-D covariance
model, in the same message as person_node's, so the belief map can use them like camera people.

Out:
  /marco/thermal/detections         marco_search_msgs/PersonDetections, source "thermal", frame_id the
                                    colour optical frame; POSITION with depth, BEARING without
                                    (bbox = thermal pixels x1 y1 x2 y2, raw sensor image)
  /marco/thermal/image/compressed   the thermal image with boxes and distances (Foxglove; needs OpenCV)
In:
  /marco/person/depth (+ /camera_info)  person_node's depth aligned to colour, downsampled
  /marco/search/sensing             std_msgs/Bool (latched): with run_when:=sensing (default) people are
                                    only published while the robot stops to sense, like person_node

person_node only sends depth while it processes frames (while sensing, by default) and while this
node subscribes. Depth older than depth_max_age_s is not used: those people are BEARINGs.
The OAK Thermal is a network device (link-local 169.254.1.222 on the USB Ethernet adapter).
"""
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Vector3
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool

from marco_search_msgs.msg import PersonDetection, PersonDetections

from . import thermal_core as tc
from .ros_util import LATCHED


class ThermalNode(Node):
    def __init__(self):
        super().__init__("thermal_node")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.run_when = p("run_when", "sensing")
        self.max_rate = max(0.2, p("max_rate_hz", 5.0))
        self.conf = p("conf", 0.35)                    # distance_compare's THERMAL_CONF
        self.smooth = p("smooth", True)                # BoxSmoother: steadier boxes, no 1-frame blips
        self.fps = p("fps", 25.0)
        self.frame_id = p("frame_id", "camera_color_optical_frame")
        self.max_range = p("max_range_m", 5.0)
        self.depth_max_age = p("depth_max_age_s", 0.5)
        self.publish_image = p("publish_image", True)
        self.image_period = 1.0 / max(0.1, p("image_rate_hz", 2.0))
        self.jpeg_quality = p("jpeg_quality", 70)
        if self.run_when not in ("sensing", "always"):
            raise ValueError(f"run_when must be sensing or always, not '{self.run_when}'")

        self.geo = tc.ThermalGeometry.load(p("calibration_path", "") or None)
        cal = self.geo.cal
        self.get_logger().info(f"Thermal calibration: {cal.source}; lens {cal.model}, thermal "
                               f"{cal.y_left_m * 100:+.1f} cm left, {cal.z_up_m * 100:+.1f} cm up of the colour "
                               f"lens; h_fov {math.degrees(self.geo.h_fov):.0f} deg")

        self.sensing = False
        self.frames = 0
        self.with_depth = 0
        self.last_image = 0.0
        self.lock = threading.Lock()
        self.depth = None              # (depth_m, intrinsics, stamp Time)
        self.depth_info = None         # rgbd Intrinsics of the depth image
        self.stop = threading.Event()
        self.pub = self.create_publisher(PersonDetections, "/marco/thermal/detections", 10)
        self.image_pub = self.create_publisher(CompressedImage, "/marco/thermal/image/compressed", 2)
        self.create_subscription(Bool, "/marco/search/sensing", self.on_sensing, LATCHED)
        self.create_subscription(CameraInfo, "/marco/person/depth/camera_info", self.on_depth_info, 2)
        self.create_subscription(Image, "/marco/person/depth", self.on_depth, 2)
        self.thread = threading.Thread(target=self.run_thermal, daemon=True)
        self.thread.start()

    # ---- inputs -------------------------------------------------------------------------------
    def active(self):
        return self.run_when == "always" or self.sensing

    def on_sensing(self, msg):
        if bool(msg.data) != self.sensing:
            self.sensing = bool(msg.data)
            if self.run_when == "sensing":
                self.get_logger().info("Thermal ON (robot sensing)" if self.sensing else
                                       f"Thermal off ({self.frames} frames so far, {self.with_depth} with depth)")

    def on_depth_info(self, msg):
        from rgbd.core import Intrinsics
        self.depth_info = Intrinsics(fx=msg.k[0], fy=msg.k[4], cx=msg.k[2], cy=msg.k[5],
                                     width=msg.width, height=msg.height)

    def on_depth(self, msg):
        info = self.depth_info
        if info is None or (info.width, info.height) != (msg.width, msg.height):
            self.get_logger().warning("Depth image without a matching camera_info yet", throttle_duration_sec=5.0)
            return
        try:
            depth = tc.depth_from_image(msg.data, msg.width, msg.height, msg.encoding)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)
            return
        with self.lock:
            self.depth = (depth, info, Time.from_msg(msg.header.stamp))

    def recent_depth(self, now):
        """(depth_m, intrinsics, age_s) of the latest depth image, or (None, None, age or None) if stale."""
        with self.lock:
            depth = self.depth
        if depth is None:
            return None, None, None
        age = (now - depth[2]).nanoseconds * 1e-9
        if age > self.depth_max_age:
            return None, None, age
        return depth[0], depth[1], age

    # ---- OAK Thermal loop ---------------------------------------------------------------------
    def run_thermal(self):
        while not self.stop.is_set():
            try:
                self.thermal_loop()
            except Exception as e:                 # camera unplugged / unreachable, model download, ...
                self.get_logger().error(f"Thermal detector stopped: {e!r}. Retrying in 3 s.")
                self.stop.wait(3.0)

    def thermal_loop(self):
        import depthai as dai
        import thermal_nn_pipeline as tnn               # thermal/ (on sys.path via thermal_core)
        from detection_utils import BoxSmoother, nn_detections
        from geometry import upright_quarter_turns
        turns = upright_quarter_turns(self.geo.cal.roll_deg)
        smoother = BoxSmoother() if self.smooth else None
        cv2 = None
        if self.publish_image:
            try:
                import cv2
            except ImportError:
                self.get_logger().warning("OpenCV missing: no thermal image")
        with dai.Pipeline(True) as dpipe:
            q_temp, q_det = tnn.build_pipeline(dpipe, fps=self.fps, quarter_turns_cw=turns)
            pairer = tnn.FramePairer(fps=self.fps)
            dpipe.start()
            self.get_logger().info(f"OAK Thermal ready ({self.fps:g} fps, YOLO on the camera, conf {self.conf}); "
                                   f"publishing {'only while sensing' if self.run_when == 'sensing' else 'always'}, "
                                   f"at most {self.max_rate:g} Hz")
            last = 0.0
            while dpipe.isRunning() and not self.stop.is_set():
                latest = None
                for msg in tnn.drain(q_temp):
                    pairer.add_temperature(msg)
                for det_msg in tnn.drain(q_det):
                    temp_msg = pairer.match(det_msg)
                    if temp_msg is None:
                        continue
                    temp_c = temp_msg.getCvFrame().astype(np.float32)
                    raw = nn_detections(tnn.detections_to_sensor(det_msg.detections, turns), temp_c,
                                        min_confidence=self.conf)
                    people = smoother.update(raw, temp_c) if smoother else raw   # every frame, for the tracks
                    latest = (temp_c, people)
                now = time.monotonic()
                if latest is None or not self.active() or now - last < 1.0 / self.max_rate:
                    time.sleep(0.005)
                    continue
                last = now
                self.process(*latest, cv2, now)

    def process(self, temp_c, people, cv2, now_mono):
        stamp = self.get_clock().now()
        t0 = time.perf_counter()
        depth, intr, age = self.recent_depth(stamp)
        zmap = self.geo.zmap(depth, intr) if depth is not None else None
        detections = tc.thermal_detections([(d.bbox, d.confidence) for d in people], self.geo, zmap)
        ms = (time.perf_counter() - t0) * 1000.0
        self.publish(detections, stamp, ms)
        if zmap is not None:
            self.with_depth += 1
        elif people:
            why = "no depth from person_node yet" if age is None else f"depth {age:.1f} s old"
            self.get_logger().warning(f"Thermal people without distance: {why} (is person_node running?)",
                                      throttle_duration_sec=10.0)
        if cv2 is not None and now_mono - self.last_image >= self.image_period:
            self.last_image = now_mono
            self.publish_annotated(cv2, temp_c, detections, stamp, zmap is not None)

    # ---- output -------------------------------------------------------------------------------
    def publish(self, detections, stamp, ms):
        msg = PersonDetections()
        msg.header.stamp, msg.header.frame_id = stamp.to_msg(), self.frame_id
        msg.frame_number = self.frames
        msg.h_fov, msg.max_range, msg.detect_ms = float(self.geo.h_fov), float(self.max_range), float(ms)
        msg.source = "thermal"
        for d in detections:
            out = PersonDetection()
            out.type = d.type
            out.confidence = float(d.confidence)
            out.bbox = [float(v) for v in d.bbox]
            if d.position is not None:
                out.position = Point(x=float(d.position[0]), y=float(d.position[1]), z=float(d.position[2]))
                out.covariance = [float(v) for v in np.asarray(d.covariance, dtype=float).reshape(9)]
            out.bearing = Vector3(x=float(d.bearing[0]), y=float(d.bearing[1]), z=float(d.bearing[2]))
            out.bearing_std = float(d.bearing_std)
            out.depth_valid_ratio = float(d.depth_valid_ratio)
            out.truncated = bool(d.truncated)
            msg.detections.append(out)
        self.pub.publish(msg)
        self.frames += 1

    def publish_annotated(self, cv2, temp_c, detections, stamp, have_depth):
        lo, hi = np.nanpercentile(temp_c, [2, 98])
        grey = np.clip((temp_c - lo) / max(hi - lo, 0.5) * 255, 0, 255).astype(np.uint8)
        scale = 3
        image = cv2.resize(cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO), None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_NEAREST)
        for d in detections:
            x1, y1, x2, y2 = (int(round(v * scale)) for v in d.bbox)
            colour = (0, 255, 0) if d.type == "POSITION" else (0, 140, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
            text = f"{d.confidence:.2f}" + (f" {d.position[2]:.1f}m" if d.position is not None else " no depth")
            cv2.putText(image, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        cv2.putText(image, f"{len(detections)} people  " + ("depth OK" if have_depth else "NO DEPTH"), (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ok, jpeg = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
        if ok:
            msg = CompressedImage()
            msg.header.stamp, msg.header.frame_id = stamp.to_msg(), "thermal_optical_frame"
            msg.format = "jpeg"
            msg.data = jpeg.tobytes()
            self.image_pub.publish(msg)

    def close(self):
        """Stop the camera thread and wait for it, so the camera is closed inside its with-block.
        A daemon thread still inside the camera library when Python exits aborts the process
        (std::terminate, core dump)."""
        self.stop.set()
        thread = getattr(self, "thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ThermalNode()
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
