# Marco person detector

RGB-D person detector for Marco, the hide-and-seek robot.

## Step 1: camera setup

- `sources/realsense.py`: `RealSenseSource` streams colour (BGR uint8) and depth aligned to colour (float32 metres, 0 = invalid) from a live D435i or a recording (`.db3`).
- `scripts/view.py`: shows colour and colourised depth side by side (0.3–5 m, black = no depth).

## Step 2: 2D person detection

- `core/detector.py`: `PersonDetector` wraps Ultralytics YOLO (`yolo26n.pt` by default) and returns person boxes `(x1, y1, x2, y2)` + confidence in original image pixels. Uses numpy + ultralytics only, so it can be reused in a ROS node.
- `scripts/detect_live.py`: live (or bag) colour stream with person boxes, detector time and loop FPS.

The first run downloads `yolo26n.pt` into this folder (needs internet once).

## Step 3: 3D position from box + depth

- `core/types.py`: `Intrinsics` and `PersonDetection` (no pyrealsense2 dependency).
- `core/localise.py`: `localise(boxes, depth_m, intrinsics, LocaliseConfig())`, pure numpy. For each box:
  depth from the central 50% x 60% of the box, kept if in [0.2, 8.0] m; with >= 50 valid pixels,
  Z = 30th percentile and the box centre is back-projected -> `POSITION`, else `BEARING` (direction only).
  Every detection gets a unit `bearing` and `bearing_std = atan((box_width/2)/fx)`.
  Camera optical frame: x right, y down, z forward, metres (front surface of the body).
- `scripts/detect_live.py`: green box = POSITION (label: conf, Z, X), orange = BEARING ("no depth").
  The thin inner rectangle is the depth region used. `d` toggles the depth view, `--print` prints detections.
- `tests/test_localise.py`: synthetic-data tests.

## Step 4: per-frame evidence

- `core/pipeline.py`: `Pipeline(detector).process(color_bgr, depth_m, intrinsics, stamp_ms, frame_number)` returns one
  `FrameEvidence` per frame, even when nobody is seen. No camera, GUI or ROS imports; the ROS node will call this.
- Covariance (POSITION only, 3x3, camera optical frame): `s_lat = a + b*r`, `s_rng = c + d*r^2`,
  `cov = s_lat^2 * I + (s_rng^2 - s_lat^2) * outer(d, d)`. The defaults are placeholders until measured. With them
  the along-ray sigma only exceeds the lateral one beyond 1 m.
- `truncated`: the box is within 2 px of an image edge.
- `FrameEvidence`: `stamp_ms`, `frame_number`, `source`, `detections`, `sensor_pose` (identity for now, from
  `identity_sensor_pose`, which ROS TF will replace), `h_fov` (radians), `max_range` (5 m). `max_range` is only
  reported; detections out to the 8 m depth limit are kept.
- `scripts/detect_live.py`: labels add `lat` and `ray` sigmas (m) and `EDGE`; the overlay shows the number of
  detections and h_fov. `--print` prints the whole `FrameEvidence` every frame, including empty ones.
- `tests/test_pipeline.py`: synthetic data with YOLO mocked.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Detection runs on the CPU (`DetectorConfig.device = "cpu"`).

## Run (from this folder)

```powershell
python -m scripts.view                          # live camera
python -m scripts.view --record recordings\test.db3   # live + record
python -m scripts.view --bag recordings\test.db3      # play back a recording

python -m scripts.detect_live                         # person detection, live
python -m scripts.detect_live --bag recordings\test.db3   # person detection on a recording
python -m scripts.detect_live --model yolo26s.pt --conf 0.5 --imgsz 480   # other settings
python -m scripts.detect_live --bag recordings\test.db3 --print           # also print 3D results
python -m scripts.detect_live --device cuda --half    # GPU + FP16 (default device "auto" = GPU if available)
python -m scripts.detect_live --trt --half            # Jetson: TensorRT FP16 engine (see "TensorRT" below)
python -m scripts.detect_live --stream --depth        # no window: view in a browser at http://localhost:8080/

python -m pytest tests -v                             # run the tests
```

`detect_live` keys: `q` quit, `space` pause, `d` toggle depth view, `s` save `snapshots/det_<time>_color.png`, `_annotated.png`, `_depth.npy`.

`--stream [PORT]` (default 8080) replaces the window with an MJPEG stream for when there is no display, e.g. over SSH. On Linux it switches on automatically when no display is found. Open the printed URL; VS Code Remote-SSH forwards the port automatically, otherwise use `ssh -L 8080:localhost:8080 <jetson>`. Keys don't apply in this mode: `--depth` starts with the depth view on, and Ctrl+C quits.

On the Jetson, use the venv that has the Jetson (CUDA) build of PyTorch: `source .venv/bin/activate` first. The system Python has no pyrealsense2 or GPU torch.

For a stationary camera, run from the repository root to print RGB-D belief-map estimates:

```powershell
python -m rgbd.scripts.detect_live --fusion-camera-to-map camera_to_map.npy
```

Supply a calibrated 4×4 NumPy matrix that maps optical coordinates (right, down, forward) to the fusion map (horizontal X/Y, metres). Use `--bag` for a recording made with that same fixed camera pose. The demo updates the belief with a measurement when the frame contains exactly one person with usable depth. Other frames run the prediction step only. The prototype grid spans X = 0–8 m and Y = 0–6 m.

To replay a recording from a moving robot, run from the repository root:

```powershell
python -m rgbd.scripts.detect_live --bag run.db3 --fusion-camera-to-base camera_to_base.npy --fusion-poses poses.csv
```

`camera_to_base.npy` is the calibrated 4×4 camera optical-to-robot-base transform. The pose CSV has header `stamp_ms,x_m,y_m,yaw_rad` and increasing timestamps on the same clock as the recording's colour-frame timestamps. X and Y are map coordinates in metres, and yaw is in radians about map Z. The replay assumes a level robot on a flat floor. It interpolates between poses up to 250 ms apart by default (`--fusion-max-pose-gap-ms`), and uses prediction only when the capture time has no pose coverage. The viewer's `--print` flag shows the capture timestamps.

For live motion, look up the camera optical-to-map transform from the robot's pose source (for example ROS TF) at image capture time. Pass it to `rgbd_position_observation(frame, camera_to_map)`, then pass that result as `visible` to `BeliefMapFilter.update_from_observations()` with the corresponding robot pose. The map peak is a search location. The navigation planner must choose a reachable goal using its own current robot pose.

The `recordings` folder must exist before you record (`mkdir recordings`). pyrealsense2 2.59 only records to `.db3` (a `.bag` path is refused), so recordings use that extension.

## TensorRT (Jetson)

`--trt` runs the detector as a TensorRT engine instead of PyTorch. The first run builds
`<model>_<imgsz>_<fp16|fp32>.engine` next to the weights (a few minutes), and later runs load it. `--half` picks
FP16, which is what you want on the Jetson. An engine is fixed to its input size and precision, so `--imgsz`/`--half`
are read back from the engine, and `--model` can also point at an `.engine` directly. Engines only run on the GPU
model and TensorRT version they were built with, so they are not in git (`*.engine`). Rebuild after a JetPack or
TensorRT upgrade by deleting the file, or with `python -m scripts.build_engine`, which builds and then times it.

```bash
python -m scripts.build_engine                  # optional: build yolo26n_640_fp16.engine now + benchmark
python -m scripts.detect_live --trt --half
python ../thermal_fusion/distance_compare.py --trt --half   # same flags for the RGB YOLO there
```

In code: `PersonDetector(DetectorConfig(tensorrt=True, half=True))`; `detector.backend` says which one is running.

One-time setup on the Jetson (JetPack 6 ships TensorRT 10.3 in NVIDIA's apt repo, not in the base image):

```bash
sudo apt install python3-libnvinfer             # TensorRT runtime + ONNX parser + Python bindings
# TensorRT always loads libnvdla_compiler.so, which apt does not pull in; match the installed L4T version
sudo apt install nvidia-l4t-dla-compiler=$(dpkg-query -W -f='${Version}' nvidia-l4t-core)
sudo ldconfig                                    # the package does not refresh the library cache itself
# the venv has no system site-packages: link the bindings into it
SP=.venv/lib/python3.10/site-packages
ln -s /usr/lib/python3.10/dist-packages/tensorrt* $SP/
pip install "onnx>=1.12,<2"                     # only needed to build engines
```

On the Orin (8 GB, 30 fps D435i), yolo26n at 640: PyTorch FP32 45 ms, PyTorch FP16 43 ms, TensorRT FP16 22 ms
per `detect()` including pre/post-processing; the same people are found, with boxes within a few pixels. Building
the engine took 9 minutes.

## Viewer controls

| Input | Action |
|---|---|
| Left-click | Print `(u, v)` and depth in metres (median of 5x5 patch, zeros ignored) |
| `space` | Pause / resume |
| `s` | Save `snapshots/snap_<time>_color.png` and `_depth.npy` (metres) |
| `q` | Quit |

## Using the source from other code

```python
from sources import RealSenseSource

with RealSenseSource(bag="recordings/test.db3") as src:
    print(src.intrinsics, src.depth_scale)
    while (frame := src.read()) is not None:
        color, depth_m, timestamp_ms, frame_number = frame
```
