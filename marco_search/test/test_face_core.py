"""Face matching maths (face_node): no ROS, no DeepFace needed."""
import math

import numpy as np
import pytest

from marco_search import face_core


def test_cosine_distance():
    assert face_core.cosine_distance([1, 0], [2, 0]) == pytest.approx(0.0)
    assert face_core.cosine_distance([1, 0], [0, 3]) == pytest.approx(1.0)
    assert face_core.cosine_distance([1, 0], [-1, 0]) == pytest.approx(2.0)
    assert face_core.cosine_distance([0, 0], [1, 0]) == math.inf


def test_real_faces_drops_the_whole_frame_stand_in():
    # DeepFace.represent(enforce_detection=False) on a frame with no face: the whole image, confidence 0
    represented = [{"embedding": [1, 0], "facial_area": {"x": 0, "y": 0, "w": 640, "h": 480}, "face_confidence": 0.0}]
    assert face_core.real_faces(represented) == []
    face = {"embedding": [1, 0], "facial_area": {"x": 10, "y": 10, "w": 80, "h": 80}, "face_confidence": 0.93}
    assert face_core.real_faces(represented + [face]) == [face]


def test_judge_uses_the_closest_face_and_the_threshold():
    reference = np.array([1.0, 0.0, 0.0])
    far = {"embedding": [0.0, 1.0, 0.0]}
    near = {"embedding": [1.0, 0.6, 0.0]}               # cos = 1/sqrt(1.36): distance ~0.1425
    match, best, scored = face_core.judge([far, near], reference, 0.50)
    assert match and best == pytest.approx(1 - 1 / math.sqrt(1.36))
    assert scored[0][0] is near and scored[1][0] is far
    assert face_core.judge([far], reference, 0.50)[:2] == (False, pytest.approx(1.0))
    assert face_core.judge([], reference, 0.50) == (False, None, [])


def test_shrink():
    assert face_core.shrink((3648, 2736, 3), 1280) == pytest.approx(1280 / 3648)
    assert face_core.shrink((480, 640, 3), 1280) == 1.0
