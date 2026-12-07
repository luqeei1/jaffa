#!/usr/bin/env python3
"""face_node: is the person in front of Marco the one in the reference photo?

search_manager switches it on (/marco/face/active) when a person is close in front of the camera,
and counts its answers (state VERIFY). While on, it takes person_node's colour frames, finds the
faces in them and compares each with the reference photo, at most rate_hz times a second. Every
check is one message on /marco/face/result, also when no face is in view.

The reference photo is the one the phone app uploads (marco_face_detection/api.py saves it as
marco_face_detection/reference.jpg). It is read again whenever the file changes, so a new photo
can be uploaded between rounds without restarting anything.

Matching is marco_face_detection/face_detection.py's: DeepFace SFace embeddings, OpenCV face
detector, cosine distance <= threshold (0.50) = match. The embeddings are compared in face_core.py,
with the reference's embedding worked out once (DeepFace.verify redid it on every check: ~6 s each).

In:
  /marco/face/active            std_msgs/Bool (latched), from search_manager: check faces while true
  /marco/person/color           sensor_msgs/Image bgr8, from person_node (only while this node
                                subscribes and a face check is on)
Out:
  /marco/face/result            std_msgs/String JSON, one per check: {"check": n, "faces": k,
                                "match": bool, "distance": closest face distance or null,
                                "threshold": t, "ms": time taken, "error": text or null}
  /marco/face/image/compressed  the frame with each face boxed and its distance (Foxglove)

Sources (parameter `source`):
  camera  person_node's frames + DeepFace (runs on marco_face_detection/face_env's Python, which has
          deepface; search_demo.launch.py picks it)
  sim     no camera, no DeepFace: check number sim_match_after matches (0 = never). For dry runs.
"""
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool, String

from . import face_core
from .ros_util import LATCHED


def default_reference():
    """marco_face_detection/reference.jpg in the jaffa repo ($JAFFA_ROOT, or above this file)."""
    roots = []
    if os.environ.get("JAFFA_ROOT", "").strip():
        roots.append(Path(os.environ["JAFFA_ROOT"]).expanduser())
    roots += list(Path(__file__).resolve().parents)
    roots += [Path.home() / "jaffa", Path.home() / "marco_ws" / "src" / "jaffa"]
    for root in roots:
        candidate = root / "marco_face_detection" / "reference.jpg"
        if candidate.parent.is_dir():
            return candidate
    return Path.home() / "jaffa" / "marco_face_detection" / "reference.jpg"


class FaceNode(Node):
    def __init__(self):
        super().__init__("face_node")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.source = p("source", "camera")
        self.reference_path = Path(os.path.expanduser(p("reference_path", "") or str(default_reference())))
        self.model_name = p("model_name", "SFace")
        self.detector_backend = p("detector_backend", "opencv")
        self.threshold = p("threshold", 0.50)
        self.min_face_confidence = p("min_face_confidence", 0.5)
        self.period = 1.0 / max(0.1, p("rate_hz", 2.0))
        self.reference_max_side = p("reference_max_side", 1280)
        self.frame_max_age_s = p("frame_max_age_s", 1.0)
        self.publish_image = p("publish_image", True)
        self.jpeg_quality = p("jpeg_quality", 70)
        self.sim_match_after = p("sim_match_after", 3)
        if self.source not in ("camera", "sim"):
            raise ValueError(f"source must be camera or sim, not '{self.source}'")

        self.lock = threading.Lock()
        self.active = False
        self.active_since = 0.0
        self.checks = 0
        self.frame = None                  # (received monotonic time, bgr image)
        self.reference = None              # embedding of the reference face
        self.reference_mtime = None
        self.reference_error = None
        self.stop = threading.Event()

        self.result_pub = self.create_publisher(String, "/marco/face/result", 10)
        self.image_pub = self.create_publisher(CompressedImage, "/marco/face/image/compressed", 2)
        self.create_subscription(Bool, "/marco/face/active", self.on_active, LATCHED)
        if self.source == "camera":
            self.create_subscription(Image, "/marco/person/color", self.on_image, 2)
            self.DeepFace = None
            self.cv2 = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # ---- inputs -------------------------------------------------------------------------------
    def on_active(self, msg):
        with self.lock:
            if bool(msg.data) and not self.active:
                self.active, self.active_since, self.checks, self.frame = True, time.monotonic(), 0, None
                self.get_logger().info("Face check ON")
            elif not msg.data and self.active:
                self.active = False
                self.get_logger().info(f"Face check off after {self.checks} check(s)")

    def on_image(self, msg):
        if msg.encoding not in ("bgr8", "rgb8"):
            self.get_logger().warning(f"/marco/person/color: unsupported encoding {msg.encoding}",
                                      throttle_duration_sec=10.0)
            return
        image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
        if msg.encoding == "rgb8":
            image = image[:, :, ::-1]
        with self.lock:
            self.frame = (time.monotonic(), image.copy())

    # ---- the checking thread ------------------------------------------------------------------
    def run(self):
        if self.source == "camera":
            try:
                self.load_deepface()
            except Exception as e:
                self.get_logger().error(f"DeepFace could not be loaded ({e!r}): no face checks. Is face_node "
                                        "running on marco_face_detection/face_env's Python?")
                return
        last, warned = 0.0, 0.0
        while not self.stop.is_set():
            now = time.monotonic()
            with self.lock:
                active, since, frame = self.active, self.active_since, self.frame
            if not active or now - last < self.period:
                self.stop.wait(0.02)
                continue
            if self.source == "sim":
                last = now
                self.sim_check()
                continue
            fresh = frame is not None and frame[0] >= since and now - frame[0] <= self.frame_max_age_s
            if not fresh:
                if now - since > 2.0 and now - warned > 5.0:
                    warned = now
                    self.get_logger().warning("Face check on, but no fresh frames on /marco/person/color "
                                              "(is person_node running, and new enough to send them?)")
                self.stop.wait(0.02)
                continue
            last = now
            with self.lock:
                self.frame = None          # each frame is checked once
            try:
                self.check(frame[1])
            except Exception as e:
                self.get_logger().error(f"Face check failed: {e!r}")
                self.publish_result(0, False, None, 0.0, error=repr(e))

    def load_deepface(self):
        t = time.monotonic()
        import cv2
        from deepface import DeepFace
        self.cv2, self.DeepFace = cv2, DeepFace
        DeepFace.build_model(self.model_name)
        self.refresh_reference()
        self.get_logger().info(f"DeepFace {self.model_name} ready in {time.monotonic() - t:.1f} s; reference "
                               f"{self.reference_path} ({'OK' if self.reference is not None else self.reference_error}); "
                               f"match = distance <= {self.threshold}")

    def represent(self, image):
        return self.DeepFace.represent(img_path=image, model_name=self.model_name,
                                       detector_backend=self.detector_backend,
                                       enforce_detection=False, align=True)

    def refresh_reference(self):
        """(Re)load the reference embedding if the photo is new or changed. Returns an error or None."""
        try:
            mtime = self.reference_path.stat().st_mtime
        except OSError:
            self.reference, self.reference_mtime = None, None
            self.reference_error = f"no reference photo at {self.reference_path} (upload one from the app)"
            return self.reference_error
        if mtime == self.reference_mtime:
            return self.reference_error
        self.reference_mtime = mtime
        image = self.cv2.imread(str(self.reference_path))
        if image is None:
            self.reference, self.reference_error = None, f"cannot read {self.reference_path}"
            return self.reference_error
        scale = face_core.shrink(image.shape, self.reference_max_side)
        if scale < 1.0:
            image = self.cv2.resize(image, None, fx=scale, fy=scale, interpolation=self.cv2.INTER_AREA)
        faces = face_core.real_faces(self.represent(image), self.min_face_confidence)
        if not faces:
            self.reference, self.reference_error = None, f"no face found in {self.reference_path}"
            self.get_logger().error(self.reference_error)
            return self.reference_error
        biggest = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
        self.reference, self.reference_error = np.asarray(biggest["embedding"], dtype=float), None
        self.get_logger().info(f"Reference photo loaded: {self.reference_path} "
                               f"({len(faces)} face(s), using the biggest)")
        return None

    def check(self, image):
        t = time.monotonic()
        error = self.refresh_reference()
        faces = face_core.real_faces(self.represent(image), self.min_face_confidence)
        if self.reference is None:
            match, best, scored = False, None, [(f, None) for f in faces]
        else:
            match, best, scored = face_core.judge(faces, self.reference, self.threshold)
        ms = (time.monotonic() - t) * 1000.0
        self.publish_result(len(faces), match, best, ms, error=error)
        if self.publish_image:
            self.publish_annotated(image, scored)

    def sim_check(self):
        n = self.checks + 1
        match = self.sim_match_after > 0 and n >= self.sim_match_after
        self.publish_result(1, match, 0.3 if match else 0.8, 0.0)

    def publish_result(self, faces, match, distance, ms, error=None):
        with self.lock:
            if not self.active:
                return                     # switched off while this check ran: nobody is counting
            self.checks += 1
            n = self.checks
        result = {"check": n, "faces": faces, "match": bool(match),
                  "distance": None if distance is None else round(float(distance), 4),
                  "threshold": self.threshold, "ms": round(ms, 1), "error": error}
        self.result_pub.publish(String(data=json.dumps(result)))
        what = ("no face" if not faces else
                f"{faces} face(s), closest {'?' if distance is None else f'{distance:.3f}'}"
                f" -> {'MATCH' if match else 'no match'}")
        self.get_logger().info(f"check {n}: {what} ({ms:.0f} ms)" + (f" [{error}]" if error else ""))

    def publish_annotated(self, image, scored):
        cv2 = self.cv2
        image = image.copy()
        for face, distance in scored:
            a = face["facial_area"]
            ok = distance is not None and distance <= self.threshold
            colour = (0, 200, 0) if ok else (0, 0, 255)
            cv2.rectangle(image, (a["x"], a["y"]), (a["x"] + a["w"], a["y"] + a["h"]), colour, 2)
            label = "?" if distance is None else f"{distance:.2f}"
            cv2.putText(image, label, (a["x"], max(15, a["y"] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        cv2.putText(image, f"face check {self.checks}  (match <= {self.threshold:.2f})", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ok, jpeg = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
        if ok:
            msg = CompressedImage()
            msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "camera_color_optical_frame"
            msg.format, msg.data = "jpeg", jpeg.tobytes()
            self.image_pub.publish(msg)

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FaceNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.close()
                node.destroy_node()
        except (KeyboardInterrupt, Exception):
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
