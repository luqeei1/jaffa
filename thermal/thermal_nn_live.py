"""
OAK Thermal - live person detection with Luxonis' pretrained on-device neural network
(luxonis/thermal-person-detection:256x192, YOLOv6, one class "person").

The network runs ON THE CAMERA; the laptop only receives the detections and the
temperature frame, pairs them, and computes peak / mean temperature and the hot
centroid inside each box (see thermal_nn_pipeline.py for the full pipeline).

Display: false-colour temperature (fixed 20-38 C) with magenta NN boxes,
"person <confidence> | <peak C>", and the hot-centroid marker.

Usage:
  python thermal_nn_live.py [--fps 25]
  python thermal_nn_live.py --turns 3        # camera mounted on its side: turn 270 deg cw before the NN
  python thermal_nn_live.py --stream         # no window: view in a browser at http://localhost:8080/

Camera mounted rotated: the image is turned upright before the NN (the model was trained on
upright people) and shown upright. --turns defaults to the roll in
../thermal_fusion/calibration/thermal_to_color.yaml (0 if that file is missing).
With no display (e.g. over SSH) the view is streamed to a browser instead of a window
(--stream [PORT], automatic on Linux); keys and the confidence slider are not available
there: use --conf, and Ctrl+C to quit.

NN boxes are smoothed over time (detection_utils.BoxSmoother) to stop them jittering;
press f to compare with the raw per-frame boxes.

Keys:
  f  toggle temporal smoothing of the NN boxes (default on)
  s  save the current frame to ./captures/ (_thermal_C.npy + _annotated.png)
  q  quit

First run downloads the model from the Luxonis model zoo (internet needed once).
Requires: pip install depthai depthai-nodes opencv-python numpy   (DepthAI v3)
"""

import argparse
import os
import sys
import time

import cv2
import depthai as dai
import numpy as np

import thermal_nn_pipeline as tnn
import thermal_viz as viz
from detection_utils import BoxSmoother, nn_detections

WINDOW = "Thermal NN person detection"
HERE = os.path.dirname(os.path.abspath(__file__))
FUSION_CALIBRATION = os.path.join(HERE, "..", "thermal_fusion", "calibration", "thermal_to_color.yaml")


def turns_from_calibration(path=FUSION_CALIBRATION):
    """Clockwise quarter turns that make the image upright, from the fusion calibration's roll."""
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            roll = float((yaml.safe_load(f) or {}).get("roll_deg", 0.0))
    except (OSError, ValueError, ImportError):
        return 0, None
    return int(round(roll / 90.0)) % 4, roll


class NNViewer:
    def __init__(self, turns=0, server=None, conf=tnn.DEFAULT_CONFIDENCE):
        self.turns = turns % 4
        self.server = server
        self.temp_c = None
        self.raw = []            # dai.ImgDetection list from the camera (already >= device floor)
        self.view = None
        self.fps = tnn.FpsCounter()
        self.pairs = 0
        self.smoother = BoxSmoother()
        self.smoothing = True
        self.shown = []          # detections drawn for the current frame
        if server is None:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            self.get_conf = tnn.confidence_trackbar(WINDOW, initial=conf, on_change=self.redraw)
        else:
            self.get_conf = lambda: conf

    def update(self, temp_msg, det_msg):
        # The sensor delivers float16; float32 avoids rounding in the statistics.
        # Shown upright: the temperature image is turned like the NN input, and the boxes
        # (upright model input, maybe letterboxed) are mapped into it.
        self.temp_c = np.ascontiguousarray(np.rot90(temp_msg.getCvFrame().astype(np.float32), -self.turns))
        self.raw = tnn.detections_to_upright(det_msg.detections, self.turns)
        self.pairs += 1
        self.fps.tick()
        # The smoother must see every frame exactly once, so it runs here and not in redraw().
        dets = nn_detections(self.raw, self.temp_c, min_confidence=self.get_conf())
        self.shown = self.smoother.update(dets, self.temp_c) if self.smoothing else dets
        self.redraw()

    def toggle_smoothing(self):
        self.smoothing = not self.smoothing
        self.smoother.reset()
        print(f"smoothing {'on' if self.smoothing else 'off'}")

    def redraw(self):
        """Also called from the trackbar callback; a new threshold applies from the next frame."""
        if self.temp_c is None:
            return
        img = tnn.thermal_panel(self.temp_c)
        tnn.draw_nn_detections(img, self.shown)
        tnn.put_lines(img, [
            f"frame {self.pairs}  |  {self.fps.fps:.1f} FPS  |  max {self.temp_c.max():.1f} C",
            f"NN: {len(self.shown)} person(s)  conf >= {self.get_conf():.2f}",
            f"smoothing {'on' if self.smoothing else 'OFF (raw)'}  [f]"
            + (f"  |  turned {90 * self.turns} deg cw" if self.turns else ""),
        ])
        self.view = img
        if self.server is not None:
            self.server.publish(img)
        else:
            cv2.imshow(WINDOW, img)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fps", type=float, default=25.0, help="thermal frame rate (default 25)")
    parser.add_argument("--turns", type=int, choices=range(4), default=None,
                        help="clockwise quarter turns that make the image upright (default: from the "
                             "thermal_fusion calibration's roll, else 0)")
    parser.add_argument("--conf", type=float, default=tnn.DEFAULT_CONFIDENCE,
                        help=f"starting confidence threshold (default {tnn.DEFAULT_CONFIDENCE})")
    parser.add_argument("--stream", nargs="?", type=int, const=8080, metavar="PORT",
                        help="serve the view to a browser on PORT (default 8080) instead of a window; "
                             "on Linux this is switched on automatically when there is no display")
    args = parser.parse_args()

    if args.turns is None:
        args.turns, roll = turns_from_calibration()
        if roll is not None:
            print(f"turns {args.turns} from the fusion calibration (roll {roll:+.2f} deg)")
    if args.turns:
        print(f"image turned {90 * args.turns} deg clockwise before the NN"
              + (" (letterboxed: people 25 % smaller to the model)" if args.turns % 2 else ""))
    if (args.stream is None and sys.platform.startswith("linux")
            and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))):
        print("No display found (e.g. SSH session): streaming to the browser instead of opening a window.")
        args.stream = 8080

    server = None
    if args.stream is not None:
        sys.path.append(os.path.join(HERE, "..", "rgbd"))
        from scripts.stream import MjpegServer          # rgbd/scripts/stream.py
        server = MjpegServer(port=args.stream)
        print("Streaming to the browser (Ctrl+C to stop): " + "  or  ".join(server.urls()))

    viewer = NNViewer(turns=args.turns, server=server, conf=args.conf)
    try:
        run(viewer, args, server)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if server is not None:
            server.close()
        else:
            cv2.destroyAllWindows()


def run(viewer, args, server):
    with dai.Pipeline(True) as pipeline:
        q_temp, q_det = tnn.build_pipeline(pipeline, fps=args.fps, quarter_turns_cw=args.turns)
        pairer = tnn.FramePairer(fps=args.fps)
        pipeline.start()
        print("Running." + ("" if server else " Keys: f smoothing, s save, q quit"))

        while pipeline.isRunning():
            for msg in tnn.drain(q_temp):
                pairer.add_temperature(msg)
            latest = None
            for det_msg in tnn.drain(q_det):
                temp_msg = pairer.match(det_msg)
                if temp_msg is not None:
                    latest = (temp_msg, det_msg)
            if latest is not None:  # show only the newest pair, so the view never lags
                viewer.update(*latest)

            if server is not None:
                time.sleep(0.005)
                continue
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or tnn.window_closed(WINDOW):
                break
            if key == ord("f"):
                viewer.toggle_smoothing()
            if key == ord("s") and viewer.view is not None:
                print(f"Saved {viz.save(viewer.temp_c, viewer.view)}_*")


if __name__ == "__main__":
    main()
