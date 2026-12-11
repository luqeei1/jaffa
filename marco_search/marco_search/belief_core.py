"""Belief-map maths for the ROS nodes, on top of Sid's sensor_fusion module. No ROS imports.

What comes from sensor_fusion unchanged: the grid, BeliefMapFilter (diffuse + Bayes update in
log space + normalise), visual_likelihood (2D Gaussian from a map-frame position and
covariance) and audio_likelihood (bearing wedge mixed with uniform clutter).

What is added here:
  * camera_likelihood: several people in one frame become a confidence-weighted mixture, as
    in multimodal_belief_live.rgbd_likelihood (re-written because that module copies the
    grid at import time and would miss configure_grid).
  * camera_miss_likelihood: "the camera looked here and saw nobody" lowers the belief inside
    its field of view. Without it the map keeps pointing at a spot that has been checked.
  * radar_tracks / radar_likelihood: the LD2450's targets over one sensing stop, grouped into
    the people it kept seeing, as a mixture of Gaussians (like the camera). The radar sees
    every person, child or not, so its floor is higher than the camera's (it counts less).
    "Nobody on the radar" reuses camera_miss_likelihood with the radar's field of view.
  * window_evidence: what one sensing stop of a camera-like sensor (RealSense YOLO or the OAK
    Thermal, whose people are placed with the RealSense depth) adds up to. A thermal person is
    applied with camera_likelihood at a higher floor (it counts less: when both cameras see the
    same person the two are not independent), "nobody warm in view" with camera_miss_likelihood.
  * summarise: peak, how concentrated the belief is around it, entropy, for the planner and
    for display.
"""
import math

import numpy as np

from .fusion_imports import sf


def configure(min_x, max_x, min_y, max_y, resolution):
    """Set the shared grid (see sensor_fusion.configure_grid)."""
    sf.configure_grid(min_x, max_x, min_y, max_y, resolution)


def grid_shape():
    return sf.XX.shape


def grid_origin():
    """Corner of cell (0, 0), as nav_msgs/OccupancyGrid wants it (the grid stores centres)."""
    return float(sf.xs[0] - sf.RESOLUTION / 2.0), float(sf.ys[0] - sf.RESOLUTION / 2.0)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def planar_pose(matrix):
    """(x, y, heading of the frame's +x axis) of a 4x4 frame-to-map transform."""
    return float(matrix[0, 3]), float(matrix[1, 3]), math.atan2(matrix[1, 0], matrix[0, 0])


def optical_heading(matrix):
    """Map-frame heading of a camera optical frame's viewing axis (+z)."""
    return math.atan2(matrix[1, 2], matrix[0, 2])


def detections_to_map(detections, camera_to_map, min_confidence=0.4):
    """Positioned detections (camera optical frame) -> [(xy, cov_xy 2x2, confidence)] in map.

    detections: iterable of objects with .type, .confidence, .position (3,), .covariance (3, 3).
    """
    rotation, translation = camera_to_map[:3, :3], camera_to_map[:3, 3]
    out = []
    for det in detections:
        if det.type != "POSITION" or not np.isfinite(det.confidence) or det.confidence < min_confidence:
            continue
        position = np.asarray(det.position, dtype=float).reshape(3)
        covariance = np.asarray(det.covariance, dtype=float).reshape(3, 3)
        if not (np.all(np.isfinite(position)) and np.all(np.isfinite(covariance))):
            continue
        map_position = rotation @ position + translation
        map_covariance = rotation @ covariance @ rotation.T
        out.append((map_position[:2].copy(), map_covariance[:2, :2].copy(), float(det.confidence)))
    return out


def camera_likelihood(map_detections, floor=1e-6):
    """Confidence-weighted mixture of Sid's visual_likelihood, one Gaussian per person.

    Several people are alternatives (any of them may be the child), not evidence that must all
    agree. Returns None if there is nothing to apply.

    floor: the likelihood everywhere away from the people, relative to 1 at a person. The person may
    be a bystander, and the child may move: with 1e-6 one sighting outweighed ~10^4 Polos and the
    belief never left that spot again (3 Dec). belief_node passes camera_floor.
    """
    if not map_detections:
        return None
    weights = np.array([c for _, _, c in map_detections], dtype=float)
    weights /= weights.sum()
    mixture = np.zeros(sf.XX.shape)
    for weight, (xy, cov_xy, _) in zip(weights, map_detections):
        covariance = np.eye(3)
        covariance[:2, :2] = cov_xy
        mixture += weight * sf.visual_likelihood(np.array([xy[0], xy[1], 0.0]), covariance)
    return np.maximum(mixture, floor)


def camera_miss_likelihood(camera_xy, camera_heading, h_fov, p_detect=0.5, min_range=0.5, max_range=3.5):
    """Negative evidence (also used for the radar, with its own field of view and range): inside the camera's view (and range) the child would probably have been
    seen, so those cells keep only (1 - p_detect) of their weight. Walls are not ray-traced, so
    p_detect is kept moderate: a child hidden behind furniture is only made less likely, not ruled out.
    """
    if not 0.0 <= p_detect < 1.0:
        raise ValueError("p_detect must be in [0, 1)")
    dx, dy = sf.XX - camera_xy[0], sf.YY - camera_xy[1]
    distance = np.hypot(dx, dy)
    off_axis = np.abs(np.arctan2(np.sin(np.arctan2(dy, dx) - camera_heading),
                                 np.cos(np.arctan2(dy, dx) - camera_heading)))
    inside = (off_axis <= h_fov / 2.0) & (distance >= min_range) & (distance <= max_range)
    likelihood = np.ones(sf.XX.shape)
    likelihood[inside] = 1.0 - p_detect
    return likelihood


def consistent_people(frames, cluster_radius=0.5, min_fraction=0.15):
    """The people one camera-like sensor kept seeing during a sensing stop, as one frame.

    frames: dicts with "people" ([(xy, cov, conf)] in the map, detections_to_map) and anything else
    (camera_xy, heading, h_fov, tf, ...), which is copied from the frame holding the strongest person.
    People are grouped across frames like radar_tracks: each joins the nearest group within
    cluster_radius of its running mean. A group seen in at least min_fraction of ALL frames is kept,
    at its median position, with its mean confidence and its most confident sighting's covariance.
    If no group is that steady, the one seen in the most frames is kept (a brief sighting still counts).

    Why (8 Dec): this used to take the single frame with the highest summed confidence. In the fusion
    check the OAK Thermal put a person at (0.94, 0.48) in 61 % of its frames, but one frame with a
    confident box on background depth at (1.98, -0.21) won, and the belief map got that.
    Returns a frame dict (a copy), or None if no frame has people.
    """
    groups = []                     # [{"sum", "n", "pts", "covs", "confs", "frames", "best"}]
    for index, frame in enumerate(frames):
        for xy, cov, conf in frame["people"]:
            xy = np.asarray(xy, dtype=float)
            best, best_d = None, cluster_radius
            for g in groups:
                d = float(np.hypot(*(g["sum"] / g["n"] - xy)))
                if d <= best_d:
                    best, best_d = g, d
            if best is None:
                best = {"sum": np.zeros(2), "n": 0, "pts": [], "confs": [], "frames": set(),
                        "best": (-1.0, None, None)}
                groups.append(best)
            best["sum"] += xy
            best["n"] += 1
            best["pts"].append(xy)
            best["confs"].append(float(conf))
            best["frames"].add(index)
            if conf > best["best"][0]:
                best["best"] = (float(conf), np.asarray(cov, dtype=float), frame)
    if not groups:
        return None
    steady = [g for g in groups if len(g["frames"]) >= min_fraction * len(frames)]
    if not steady:
        steady = [max(groups, key=lambda g: (len(g["frames"]), g["best"][0]))]
    steady.sort(key=lambda g: -len(g["frames"]))
    out = dict(steady[0]["best"][2])
    out["people"] = [(np.median(np.array(g["pts"]), axis=0), g["best"][1], float(np.mean(g["confs"])))
                     for g in steady]
    out["fractions"] = [len(g["frames"]) / len(frames) for g in steady]
    return out


def window_evidence(frames):
    """What the frames one camera-like sensor sent during a sensing stop add up to.

    frames: dicts with "people" (detections_to_map output: positioned people in the map) and
    "seen" (how many detections passed the confidence threshold, with a position or not).
    Returns (kind, frame):
      ("people", frame)   the people seen consistently over the stop (consistent_people)
      ("miss", last)      nobody in any frame: "nobody here" inside the last frame's view
      ("unplaced", None)  someone was seen but never with a position (no depth for the box):
                          neither a person to place nor evidence that nobody is there
      ("none", None)      no frames at all
    """
    if not frames:
        return "none", None
    if any(f["people"] for f in frames):
        return "people", consistent_people(frames)
    if any(f.get("seen", 0) for f in frames):
        return "unplaced", None
    return "miss", frames[-1]


def radar_targets_to_map(points, radar_to_map, min_range=0.3, max_range=6.0):
    """Radar targets (x, y) in radar_link -> map-frame xy, dropping those outside the radar's range."""
    rotation, translation = radar_to_map[:3, :3], radar_to_map[:3, 3]
    out = []
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)) or not min_range <= math.hypot(x, y) <= max_range:
            continue
        out.append((rotation @ np.array([x, y, 0.0]) + translation)[:2].copy())
    return out


def radar_tracks(frames, cluster_radius=0.5, min_fraction=0.3):
    """The people the radar kept seeing during one sensing stop.

    frames: one list of map-frame xy targets per radar frame (empty list = frame with nobody).
    Targets are grouped greedily: each joins the nearest group within cluster_radius of its
    running mean, else starts a new one. The LD2450's slot numbers are not used: they can
    swap between people. A group seen in fewer than min_fraction of the frames is dropped
    (multipath ghosts and passers-by flicker in and out).

    Returns [(xy (median), fraction of frames it was in)], strongest first.
    """
    if not frames:
        return []
    groups = []                                  # [{"sum": xy sum, "points": [...], "frames": set()}]
    for index, targets in enumerate(frames):
        for xy in targets:
            xy = np.asarray(xy, dtype=float)
            best, best_d = None, cluster_radius
            for g in groups:
                d = float(np.hypot(*(g["sum"] / len(g["points"]) - xy)))
                if d <= best_d:
                    best, best_d = g, d
            if best is None:
                best = {"sum": np.zeros(2), "points": [], "frames": set()}
                groups.append(best)
            best["sum"] += xy
            best["points"].append(xy)
            best["frames"].add(index)
    tracks = []
    for g in groups:
        fraction = len(g["frames"]) / len(frames)
        if fraction >= min_fraction:
            tracks.append((np.median(np.array(g["points"]), axis=0), fraction))
    return sorted(tracks, key=lambda t: -t[1])


def radar_likelihood(tracks, std_m=0.3, floor=0.2):
    """Mixture of isotropic Gaussians at the radar's people, weighted by how often each was seen.

    Like camera_likelihood, the people are alternatives. floor = the likelihood away from them
    (1 at a person): 0.2 = a radar person counts ~5x, less than a camera sighting (~20x),
    because the radar cannot tell the child from an adult. Returns None if there are no tracks.
    """
    if not tracks:
        return None
    weights = np.array([f for _, f in tracks], dtype=float)
    weights /= weights.sum()
    mixture = np.zeros(sf.XX.shape)
    for weight, (xy, _) in zip(weights, tracks):
        d2 = (sf.XX - xy[0]) ** 2 + (sf.YY - xy[1]) ** 2
        mixture += weight * np.exp(-0.5 * d2 / std_m ** 2)
    mixture /= mixture.max()
    return np.maximum(mixture, floor)


def audio_map_likelihood(observation, mic_xy, mic_yaw, max_reliability=0.8, min_confidence=0.4):
    """Sid's audio_likelihood for a SoundEvent already turned into an AudioObservation.

    Reliability (how much the wedge counts against uniform clutter) is the direction confidence,
    capped as in multimodal_belief_live. Returns (likelihood or None, map bearing in rad).
    """
    reliability = float(min(max_reliability, observation.confidence))
    likelihood, used = sf.audio_likelihood(observation, robot_xy=np.asarray(mic_xy, dtype=float),
                                           robot_yaw=float(mic_yaw), reliability=reliability,
                                           min_confidence=float(min_confidence))
    return (likelihood if used else None), wrap(mic_yaw + observation.bearing_rad)


def summarise(belief, radius=0.75):
    """Numbers that say what the belief map currently believes.

    peak_xy        most likely cell (maximum a posteriori)
    peak_ratio     peak probability / uniform probability (1 = no information)
    mass_near_peak probability inside `radius` m of the peak (how localised the child is)
    mean_xy, cov   mean and covariance of that local mass (for an uncertainty ellipse)
    entropy_ratio  entropy / entropy of the uniform map (1 = no information, 0 = certain)
    """
    belief = np.asarray(belief, dtype=float)
    index = np.unravel_index(int(np.argmax(belief)), belief.shape)
    peak_xy = (float(sf.XX[index]), float(sf.YY[index]))
    near = np.hypot(sf.XX - peak_xy[0], sf.YY - peak_xy[1]) <= radius
    local = belief[near]
    mass = float(local.sum())
    if mass > 0:
        w = local / mass
        px, py = sf.XX[near], sf.YY[near]
        mx, my = float(np.sum(w * px)), float(np.sum(w * py))
        dx, dy = px - mx, py - my
        cov = np.array([[np.sum(w * dx * dx), np.sum(w * dx * dy)],
                        [np.sum(w * dx * dy), np.sum(w * dy * dy)]])
    else:
        mx, my, cov = peak_xy[0], peak_xy[1], np.eye(2) * radius ** 2
    positive = belief[belief > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    return {
        "peak_xy": peak_xy,
        "peak_ratio": float(belief[index] * belief.size),
        "mass_near_peak": mass,
        "mean_xy": (mx, my),
        "cov_xy": cov,
        "entropy_ratio": entropy / math.log(belief.size),
    }


def to_occupancy_values(belief, ratio_max=20.0):
    """Belief -> 0..100 for an OccupancyGrid view: 100 * (belief / uniform) / ratio_max, clipped.

    Same fixed scale as Sid's live plots (belief relative to the uniform prior, saturating at 20x),
    so colours mean the same thing from one update to the next.
    """
    ratio = np.asarray(belief, dtype=float) * belief.size
    return np.clip(np.round(100.0 * ratio / ratio_max), 0, 100).astype(np.int8)


def near_any(xy, spots, radius):
    """True if map xy is within radius of any of the spots [(x, y)]."""
    return any((xy[0] - x) ** 2 + (xy[1] - y) ** 2 <= radius * radius for x, y in spots)


def drop_near(people, spots, radius):
    """Leave out the people (camera / thermal [(xy, cov, conf)] or radar [(xy, fraction)]) standing
    within radius of a spot ruled out by a failed face check."""
    if not spots:
        return list(people)
    return [p for p in people if not near_any(p[0], spots, radius)]


def not_here_likelihood(xy, radius=1.0, keep=0.05):
    """A face check said the person at xy is not the child: the cells within radius keep only `keep`
    of their weight (soft edge over the outer 30 %, so the belief does not get a sharp hole)."""
    d = np.hypot(sf.XX - xy[0], sf.YY - xy[1])
    inner = 0.7 * radius
    t = np.clip((d - inner) / max(radius - inner, 1e-9), 0.0, 1.0)     # 0 inside, 1 at the edge
    return keep + (1.0 - keep) * t


def bearings_agree(xy_a, angle_a, xy_b, angle_b, tolerance=math.radians(30.0), max_range=8.0, min_range=0.3):
    """Can one child explain both Polo bearings? True if some point along bearing a (min_range to
    max_range from xy_a) lies within tolerance of bearing b as seen from xy_b (and at least
    min_range from it). From the same spot that is simply |angle_a - angle_b| <= tolerance; from two
    spots it means the two wedges cross in front of both microphones.

    9 Dec 21:39: the first Polo said +48 deg, the second -40 deg; the child was at -40.
    """
    xy_a, xy_b = np.asarray(xy_a, dtype=float), np.asarray(xy_b, dtype=float)
    r = np.arange(min_range, max_range + 1e-9, 0.1)
    px, py = xy_a[0] + r * math.cos(angle_a), xy_a[1] + r * math.sin(angle_a)
    dx, dy = px - xy_b[0], py - xy_b[1]
    off = np.abs(np.arctan2(np.sin(np.arctan2(dy, dx) - angle_b), np.cos(np.arctan2(dy, dx) - angle_b)))
    return bool(np.any((off <= tolerance) & (np.hypot(dx, dy) >= min_range)))


def steady_bearing(frames, cluster=math.radians(8.0), min_fraction=0.2, min_frames=2):
    """The direction one camera-like sensor kept seeing someone in, when it never had a position.

    frames: dicts with "bearings": [(origin_xy, map angle, std, confidence)] (people with a direction
    but no depth). Bearings join the group whose mean direction is within `cluster`; the group seen in
    the most frames is kept if it is in at least min_fraction of ALL frames and min_frames frames.
    Returns {"origin_xy", "angle", "std", "confidence", "fraction"} or None.
    """
    groups = []                     # [{"vec": complex sum, "frames": set, "items": [...]}]
    for index, frame in enumerate(frames):
        for origin, angle, std, conf in frame.get("bearings", []):
            unit = complex(math.cos(angle), math.sin(angle))
            best, best_d = None, cluster
            for g in groups:
                d = abs(math.atan2(math.sin(angle - math.atan2(g["vec"].imag, g["vec"].real)),
                                   math.cos(angle - math.atan2(g["vec"].imag, g["vec"].real))))
                if d <= best_d:
                    best, best_d = g, d
            if best is None:
                best = {"vec": 0j, "frames": set(), "items": []}
                groups.append(best)
            best["vec"] += unit
            best["frames"].add(index)
            best["items"].append((np.asarray(origin, dtype=float), angle, float(std), float(conf)))
    if not groups or not frames:
        return None
    g = max(groups, key=lambda g: (len(g["frames"]), abs(g["vec"])))
    fraction = len(g["frames"]) / len(frames)
    if fraction < min_fraction or len(g["frames"]) < min_frames:
        return None
    items = g["items"]
    return {"origin_xy": np.median(np.array([o for o, _, _, _ in items]), axis=0),
            "angle": float(math.atan2(g["vec"].imag, g["vec"].real)),
            "std": float(np.median([s for _, _, s, _ in items])),
            "confidence": float(np.mean([c for _, _, _, c in items])),
            "fraction": fraction}


def bearing_likelihood(origin_xy, angle, std, min_range=0.5, max_range=8.0, floor=0.3):
    """Someone is in this direction (a thermal box without depth), distance unknown: an angular
    Gaussian of width std between min_range and max_range from origin_xy, floor elsewhere.
    floor 0.3 = the wedge counts ~3x: less than a placed thermal person (~5x), it says nothing about
    the distance and the person may be anyone warm."""
    dx, dy = sf.XX - origin_xy[0], sf.YY - origin_xy[1]
    distance = np.hypot(dx, dy)
    error = np.arctan2(np.sin(np.arctan2(dy, dx) - angle), np.cos(np.arctan2(dy, dx) - angle))
    wedge = np.exp(-0.5 * (error / max(std, 1e-3)) ** 2)
    wedge[(distance < min_range) | (distance > max_range)] = 0.0
    return floor + (1.0 - floor) * wedge
