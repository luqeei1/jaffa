"""2D person detector wrapping Ultralytics YOLO.

Kept free of pyrealsense2, cv2 GUI and ROS imports so it can be reused
unchanged inside a ROS 2 node. Depends on numpy + ultralytics only.
"""

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PERSON_CLASS_ID = 0


@dataclass
class DetectorConfig:
    model_path: str = "yolo26n.pt"  # .pt weights, or a TensorRT .engine built by build_engine()
    conf: float = 0.3
    imgsz: int = 640
    device: str = "auto"  # "auto" = first CUDA GPU if available, else CPU; or "cpu", "cuda", "cuda:0", "0", ...
    half: bool = False  # FP16 inference; GPU only, ignored on CPU
    tensorrt: bool = False  # run model_path (.pt) as a TensorRT engine, built and cached on first use; GPU only


def engine_path_for(model_path, imgsz, half):
    """Where the engine built from `model_path` is cached: next to it, named by size and precision."""
    p = Path(model_path)
    return p.with_name(f"{p.stem}_{imgsz}_{'fp16' if half else 'fp32'}.engine")


def read_engine_metadata(path):
    """The JSON header Ultralytics writes before the engine: {"imgsz": [h, w], "args": {...}, ...}.

    Read directly from the file so no TensorRT import is needed. Returns {} for an engine without one.
    """
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(4), byteorder="little", signed=True)
        if not 0 < n < 1 << 20:
            return {}
        try:
            return json.loads(f.read(n).decode())
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}


def engine_is_fp16(meta):
    args = meta.get("args", {})
    return bool(args.get("half")) or str(args.get("quantize")) in ("16", "fp16")


def build_engine(model_path, imgsz=640, half=True, device="cuda:0", out=None):
    """Export `model_path` (.pt) to a TensorRT engine for this GPU; returns its path.

    Takes a few minutes on a Jetson. The engine only runs on the same GPU model and TensorRT version
    it was built with, and only at `imgsz`. Exported in a temporary folder so no stray .onnx (or an
    existing <stem>.engine) is left behind or overwritten next to the weights.
    """
    from ultralytics import YOLO

    model = YOLO(str(model_path))  # downloads e.g. yolo26n.pt on first use
    src = Path(getattr(model, "ckpt_path", None) or model_path)
    out = Path(out) if out else engine_path_for(src, imgsz, half)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_pt = Path(tmp) / src.name
        shutil.copy2(src, tmp_pt)
        exported = YOLO(str(tmp_pt)).export(
            format="engine", imgsz=imgsz, quantize=16 if half else None, device=device,
            simplify=False,  # onnxslim + onnxruntime are not needed: TensorRT optimises the graph itself
            verbose=False,
        )
        shutil.move(str(exported), out)
    return out


def resolve_device(device):
    """Turn "auto" into "cuda:0" when torch sees a GPU, otherwise "cpu"; pass anything else through."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Detection:
    """One person detection; bbox is (x1, y1, x2, y2) in original image pixels."""
    bbox: tuple[float, float, float, float]
    confidence: float


def _to_numpy(x):
    if hasattr(x, "cpu"):  # torch tensor
        x = x.cpu()
    return np.asarray(x)


class PersonDetector:
    """Detects people in BGR images.

    Pass `model` to inject a ready model (e.g. a mock in tests); it must provide
    `predict(source, **kwargs)` returning Ultralytics-style results.
    """

    def __init__(self, config=None, model=None):
        self.config = config or DetectorConfig()
        self.device = resolve_device(self.config.device)
        self.half = self.config.half and self.device != "cpu"
        self.imgsz = self.config.imgsz
        self.model_path = self.config.model_path
        self.engine_built = False  # True when this run built the engine (first use)

        self.tensorrt = self.config.tensorrt or str(self.model_path).endswith(".engine")
        if self.tensorrt:
            if self.device == "cpu":
                raise RuntimeError("TensorRT needs a CUDA GPU, but the device is the CPU "
                                   "(no GPU seen by PyTorch, or --device cpu)")
            if not str(self.model_path).endswith(".engine"):
                engine = engine_path_for(self.model_path, self.imgsz, self.half)
                if not engine.exists():
                    print(f"Building TensorRT engine {engine} (first use, takes a few minutes)...")
                    engine = build_engine(self.model_path, self.imgsz, self.half, self.device, engine)
                    self.engine_built = True
                self.model_path = str(engine)
            if Path(self.model_path).exists():
                # Size and precision are fixed when the engine is built: take them from the engine.
                meta = read_engine_metadata(self.model_path)
                if meta.get("imgsz"):
                    self.imgsz = max(meta["imgsz"])
                self.half = engine_is_fp16(meta)

        if model is None:
            from ultralytics import YOLO
            model = YOLO(self.model_path, task="detect")
        self.model = model

    @property
    def backend(self):
        return "TensorRT" if self.tensorrt else "PyTorch"

    def detect(self, color_bgr):
        """Return a list of Detection for people in a BGR uint8 image ([] if none)."""
        kwargs = {}
        if not self.tensorrt and self.half:
            kwargs["quantize"] = 16  # FP16; replaces Ultralytics' deprecated `half=True` (an engine has its own)
        results = self.model.predict(
            color_bgr,
            conf=self.config.conf,
            imgsz=self.imgsz,
            device=self.device,
            classes=[PERSON_CLASS_ID],
            verbose=False,
            **kwargs,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
        confs = _to_numpy(boxes.conf).reshape(-1)
        return [
            Detection(bbox=tuple(float(v) for v in box), confidence=float(c))
            for box, c in zip(xyxy, confs)
        ]

    def warmup(self, height=480, width=640):
        """Run one inference on a black frame so the first real frame isn't slow."""
        self.detect(np.zeros((height, width, 3), dtype=np.uint8))
