"""Tests for core.detector's TensorRT handling, with YOLO and the engine build mocked (no GPU needed)."""

import json

import numpy as np
import pytest

from core import detector as det_mod
from core.detector import (
    DetectorConfig,
    PersonDetector,
    engine_is_fp16,
    engine_path_for,
    read_engine_metadata,
)


class RecordingModel:
    """Stands in for ultralytics.YOLO: records predict() kwargs, returns no detections."""

    def __init__(self):
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append(kwargs)
        return []


def write_engine(path, imgsz=640, half=True):
    meta = json.dumps({"imgsz": [imgsz, imgsz], "args": {"batch": 1, "half": half}}).encode()
    path.write_bytes(len(meta).to_bytes(4, "little", signed=True) + meta + b"\x00" * 16)
    return path


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    """Pretend "auto" resolves to a GPU, so the tests run the same on any machine."""
    real = det_mod.resolve_device
    monkeypatch.setattr(det_mod, "resolve_device", lambda d: "cuda:0" if d == "auto" else real(d))


def test_engine_path_encodes_size_and_precision(tmp_path):
    pt = tmp_path / "yolo26n.pt"
    assert engine_path_for(pt, 640, True) == tmp_path / "yolo26n_640_fp16.engine"
    assert engine_path_for("yolo26s.pt", 480, False).name == "yolo26s_480_fp32.engine"


def test_read_engine_metadata(tmp_path):
    meta = read_engine_metadata(write_engine(tmp_path / "a.engine", imgsz=480, half=True))
    assert meta["imgsz"] == [480, 480]
    assert engine_is_fp16(meta)


def test_read_engine_metadata_without_header(tmp_path):
    raw = tmp_path / "raw.engine"
    raw.write_bytes(b"\xff\xff\xff\x7f" + b"\x00" * 32)  # no Ultralytics JSON header
    assert read_engine_metadata(raw) == {}


def test_engine_is_fp16_from_quantize():
    assert engine_is_fp16({"args": {"quantize": 16}})
    assert not engine_is_fp16({"args": {"quantize": None, "half": False}})
    assert not engine_is_fp16({})


def test_tensorrt_on_cpu_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="CUDA"):
        PersonDetector(DetectorConfig(model_path=str(tmp_path / "m.pt"), tensorrt=True, device="cpu"),
                       model=RecordingModel())


def test_engine_built_once_then_reused(tmp_path, monkeypatch):
    built = []

    def fake_build(model_path, imgsz, half, device, out):
        built.append((model_path, imgsz, half, device))
        return write_engine(out, imgsz, half)

    monkeypatch.setattr(det_mod, "build_engine", fake_build)
    cfg = DetectorConfig(model_path=str(tmp_path / "yolo26n.pt"), tensorrt=True, half=True)

    first = PersonDetector(cfg, model=RecordingModel())
    assert first.engine_built and first.model_path.endswith("yolo26n_640_fp16.engine")
    second = PersonDetector(cfg, model=RecordingModel())
    assert not second.engine_built and second.model_path == first.model_path
    assert built == [(str(tmp_path / "yolo26n.pt"), 640, True, "cuda:0")]


def test_engine_settings_override_config(tmp_path):
    engine = write_engine(tmp_path / "custom.engine", imgsz=480, half=True)
    model = RecordingModel()
    d = PersonDetector(DetectorConfig(model_path=str(engine), imgsz=640, half=False), model=model)
    assert d.tensorrt and d.backend == "TensorRT"
    assert (d.imgsz, d.half) == (480, True)

    d.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    kwargs = model.calls[0]
    assert kwargs["imgsz"] == 480
    assert "quantize" not in kwargs  # precision is baked into the engine


def test_pytorch_half_still_passes_quantize():
    model = RecordingModel()
    d = PersonDetector(DetectorConfig(device="cuda:0", half=True), model=model)
    assert d.backend == "PyTorch"
    d.detect(np.zeros((48, 64, 3), dtype=np.uint8))
    assert model.calls[0]["quantize"] == 16
