"""Face matching maths for face_node: no ROS, no DeepFace imports (tested without either).

face_node gets one embedding per face from DeepFace.represent (SFace by default) and compares it
with the reference photo's embedding here. This is what DeepFace.verify does inside, but verify
also re-detects the reference photo on every call: with the phone's 3648 x 2736 photo that took
about 6 s per check on the Orin, against about 0.15 s for one camera frame here.
"""
import math

import numpy as np


def cosine_distance(a, b):
    """1 - cos(angle) between two embeddings: 0 = same direction, 1 = unrelated (DeepFace's metric)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return math.inf
    return float(1.0 - (a @ b) / (na * nb))


def real_faces(represented, min_confidence=0.5):
    """DeepFace.represent results -> the ones that are faces.

    With enforce_detection=False, a frame without a face still comes back as one "face": the whole
    image, with face_confidence 0. Those (and weak detections) are dropped here.
    """
    return [r for r in represented if float(r.get("face_confidence") or 0.0) >= min_confidence]


def judge(faces, reference, threshold):
    """Compare every face with the reference embedding.

    faces: [{"embedding": [...], "facial_area": {...}, ...}] (DeepFace.represent, real faces only).
    Returns (match, best_distance or None, [(face, distance)] closest first). match = the closest
    face is within threshold (distance <= threshold, as in marco_face_detection/face_detection.py).
    """
    scored = sorted(((f, cosine_distance(f["embedding"], reference)) for f in faces), key=lambda fd: fd[1])
    if not scored:
        return False, None, []
    best = scored[0][1]
    return best <= threshold, best, scored


def shrink(shape, max_side):
    """Scale factor (<= 1) that brings an image of `shape` (h, w, ...) down to max_side pixels."""
    longest = max(shape[0], shape[1])
    return 1.0 if longest <= max_side or max_side <= 0 else max_side / float(longest)
