
import cv2
import numpy as np
import pyrealsense2 as rs
import time

from pathlib import Path
from deepface import DeepFace

WIDTH = 640
HEIGHT = 480
FPS = 15

CUSTOM_THRESHOLD = 0.50
CHECK_INTERVAL = 10

CAMERA_MODE = "RGB"

REFERENCE_PATH = Path(__file__).resolve().parent / "reference.jpg"
CASCADE_PATH = Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml"

print("[DEBUG] Starting face detection...", flush=True)

# ----------------------------------
# LOAD REFERENCE
# ----------------------------------

print("[DEBUG] Loading reference image...", flush=True)

referenceImg = cv2.imread(str(REFERENCE_PATH))

if referenceImg is None:
    raise RuntimeError(f"Reference image not found: {REFERENCE_PATH}")

print(f"[DEBUG] Reference loaded: {referenceImg.shape}", flush=True)

# ----------------------------------
# LOAD FACE DETECTOR
# ----------------------------------

print(f"[DEBUG] Loading cascade: {CASCADE_PATH}", flush=True)

face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))

if face_cascade.empty():
    raise RuntimeError("Failed to load OpenCV face detector")

print("[DEBUG] Face detector loaded successfully", flush=True)

# ----------------------------------
# FACE VERIFICATION
# ----------------------------------

def check_face(face_image):
    referenceImg = cv2.imread(str(REFERENCE_PATH))

    if referenceImg is None:
        print("[ERROR] Could not load reference image", flush=True)
        return False

    print("[DEBUG] Loaded latest reference image", flush=True)

    print("[DEBUG] Starting DeepFace verification...", flush=True)
    print(f"[DEBUG] Face crop shape: {face_image.shape}", flush=True)

    start = time.time()

    try:
        result = DeepFace.verify(
            img1_path=face_image,
            img2_path=referenceImg,
            model_name="SFace",
            detector_backend="opencv",
            enforce_detection=False,
            align=True
        )

        elapsed = time.time() - start
        distance = result["distance"]
        match = distance <= CUSTOM_THRESHOLD

        print(f"[DEBUG] DeepFace took {elapsed:.2f}s", flush=True)
        print(f"[DEBUG] Distance: {distance:.4f}", flush=True)
        print(f"[DEBUG] Threshold: {CUSTOM_THRESHOLD}", flush=True)
        print(f"[DEBUG] DeepFace verified: {result['verified']}", flush=True)

        if match:
            print("\nMATCH!", flush=True)
        else:
            print("\nNOT MATCHED", flush=True)

        return match

    except Exception:
    	import traceback
    	traceback.print_exc()
    	return False


# ----------------------------------
# MAIN CAMERA LOOP
# ----------------------------------

def main():

    print("[DEBUG] Initialising RealSense...", flush=True)

    context = rs.context()
    devices = context.query_devices()

    print(f"[DEBUG] RealSense devices found: {len(devices)}", flush=True)

    for device in devices:
        print(
            "[DEBUG] Device:",
            device.get_info(rs.camera_info.name),
            flush=True
        )

    pipeline = rs.pipeline()
    config = rs.config()

    if CAMERA_MODE == "RGB":
        config.enable_stream(
            rs.stream.color,
            WIDTH,
            HEIGHT,
            rs.format.bgr8,
            FPS
        )
    else:
        config.enable_stream(
            rs.stream.infrared,
            1,
            WIDTH,
            HEIGHT,
            rs.format.y8,
            FPS
        )

    started = False
    counting = 0
    last_debug = time.monotonic()
    debug_frames = 0

    try:
        print("[DEBUG] Starting RealSense pipeline...", flush=True)

        profile = pipeline.start(config)
        started = True

        print("[DEBUG] Camera started successfully", flush=True)

        if CAMERA_MODE == "Infrared":
            for sensor in profile.get_device().query_sensors():
                if sensor.supports(rs.option.emitter_enabled):
                    sensor.set_option(rs.option.emitter_enabled, 1)
                    print("[DEBUG] IR emitter enabled", flush=True)
                    break

        print("[DEBUG] Entering camera loop...", flush=True)

        while True:

            frames = pipeline.poll_for_frames()

            if not frames:
                if time.monotonic() - last_debug >= 5:
                    print(
                        f"[DEBUG] No frames received for 5s "
                        f"(processed frames: {counting})",
                        flush=True
                    )
                    last_debug = time.monotonic()
                time.sleep(0.01)
                continue

            if CAMERA_MODE == "RGB":
                camera_frame = frames.get_color_frame()
            else:
                camera_frame = frames.get_infrared_frame(1)

            if not camera_frame:
                print("[DEBUG] Frameset received but camera frame missing", flush=True)
                continue

            frame = np.asanyarray(camera_frame.get_data())

            if CAMERA_MODE == "Infrared":
                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_GRAY2BGR
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(40, 40)
            )

            counting += 1
            debug_frames += 1

            if time.monotonic() - last_debug >= 5:
                print(
                    f"[DEBUG] Frames processed: {counting} | "
                    f"Frames since last report: {debug_frames} | "
                    f"Frame shape: {frame.shape} | "
                    f"Faces detected this frame: {len(faces)}",
                    flush=True
                )
                last_debug = time.monotonic()
                debug_frames = 0

            if len(faces) > 0:
                print(
                    f"[DEBUG] Face detected! Count: {len(faces)} "
                    f"| Frame: {counting}",
                    flush=True
                )

            if (
                len(faces) > 0
            ):
                print("[DEBUG] Verification interval reached", flush=True)

                for x, y, w, h in faces:

                    padding = int(max(w, h) * 0.25)

                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(frame.shape[1], x + w + padding)
                    y2 = min(frame.shape[0], y + h + padding)

                    face_crop = frame[y1:y2, x1:x2].copy()

                    if check_face(face_crop):
                        return

    except KeyboardInterrupt:
        print("\n[DEBUG] Stopped by user", flush=True)

    except Exception as e:
        print(f"[ERROR] Camera loop failed: {repr(e)}", flush=True)
        raise

    finally:
        if started:
            print("[DEBUG] Stopping camera...", flush=True)
            pipeline.stop()

        print("[DEBUG] Process exiting", flush=True)


if __name__ == "__main__":
    main()
