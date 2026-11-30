"""Build (or rebuild) the TensorRT engine for the person detector, ahead of the first --trt run.

Run from the rgbd folder, on the Jetson that will use it:
    python -m scripts.build_engine                 # yolo26n.pt, 640, FP16 -> yolo26n_640_fp16.engine
    python -m scripts.build_engine --fp32          # -> yolo26n_640_fp32.engine
    python -m scripts.build_engine --imgsz 480 --model yolo26s.pt

An engine only runs on the GPU model and TensorRT version it was built with: rebuild after a
JetPack/TensorRT upgrade. It takes a few minutes. Then:
    python -m scripts.detect_live --trt --half     # or --model yolo26n_640_fp16.engine
"""

import argparse
import time

from core.detector import DetectorConfig, PersonDetector, build_engine, engine_path_for, resolve_device


def main():
    defaults = DetectorConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=defaults.model_path, help="YOLO .pt weights (downloaded on first use)")
    parser.add_argument("--imgsz", type=int, default=defaults.imgsz, help="input size the engine is fixed to")
    parser.add_argument("--fp32", action="store_true", help="FP32 engine instead of FP16 (slower, same accuracy)")
    parser.add_argument("--device", default="cuda:0", help="GPU to build for")
    parser.add_argument("--bench", type=int, default=50, metavar="N",
                        help="time N inferences on a black frame afterwards (0 = skip)")
    args = parser.parse_args()

    if resolve_device(args.device) == "cpu":
        raise SystemExit("TensorRT needs a CUDA GPU")
    half = not args.fp32
    out = engine_path_for(args.model, args.imgsz, half)
    t0 = time.perf_counter()
    print(f"Building {out} from {args.model} (imgsz {args.imgsz}, {'FP16' if half else 'FP32'})...")
    out = build_engine(args.model, args.imgsz, half, args.device, out)
    print(f"Built {out} in {time.perf_counter() - t0:.0f} s")

    if args.bench:
        import numpy as np
        det = PersonDetector(DetectorConfig(model_path=str(out), device=args.device))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(5):
            det.detect(frame)
        t0 = time.perf_counter()
        for _ in range(args.bench):
            det.detect(frame)
        ms = (time.perf_counter() - t0) / args.bench * 1000
        print(f"detect() on a 640x480 frame: {ms:.1f} ms ({1000 / ms:.0f} fps), incl. pre/post-processing")


if __name__ == "__main__":
    main()
