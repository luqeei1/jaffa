"""Belief maths on top of Sid's sensor_fusion grid: no ROS needed."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from marco_search import belief_core as core
from marco_search.fusion_imports import sf, sound_observation


@pytest.fixture(autouse=True)
def grid():
    core.configure(-4.0, 6.0, -5.0, 5.0, 0.1)
    yield


def test_configure_grid_covers_negative_map_coordinates():
    assert sf.xs[0] == pytest.approx(-4.0) and sf.xs[-1] == pytest.approx(6.0, abs=0.11)
    assert sf.XX.shape == (len(sf.ys), len(sf.xs))
    ox, oy = core.grid_origin()
    assert ox == pytest.approx(-4.05) and oy == pytest.approx(-5.05)


def test_polo_wedge_then_camera_localises_child_at_negative_coordinates():
    fusion = sf.BeliefMapFilter(diffusion_amount=0.0)
    child = np.array([-2.0, -3.0])
    event = SimpleNamespace(keyword="polo", type="keyword", azimuth=math.atan2(child[1], child[0]),
                            azimuth_std=math.radians(8), confidence=0.9)
    obs = sound_observation(event)                                   # Sid's adapter
    likelihood, bearing = core.audio_map_likelihood(obs, (0.0, 0.0), 0.0)
    fusion.update(audio=likelihood)
    s = core.summarise(fusion.belief)
    assert s["peak_ratio"] > 3
    assert abs(math.atan2(s["peak_xy"][1], s["peak_xy"][0]) - bearing) < math.radians(10)

    camera_to_map = np.eye(4)
    det = SimpleNamespace(type="POSITION", confidence=0.9, position=np.array([child[0], child[1], 0.0]),
                          covariance=np.eye(3) * 0.04)
    fusion.update(visual=core.camera_likelihood(core.detections_to_map([det], camera_to_map)))
    s = core.summarise(fusion.belief)
    assert np.hypot(*(np.array(s["peak_xy"]) - child)) < 0.15
    assert s["mass_near_peak"] > 0.5


def test_two_people_are_alternatives_not_both_required():
    a = SimpleNamespace(type="POSITION", confidence=0.9, position=np.array([2.0, 2.0, 0.0]), covariance=np.eye(3) * 0.04)
    b = SimpleNamespace(type="POSITION", confidence=0.9, position=np.array([2.0, -2.0, 0.0]), covariance=np.eye(3) * 0.04)
    likelihood = core.camera_likelihood(core.detections_to_map([a, b], np.eye(4)))
    i = lambda x, y: (int(round((y - sf.ys[0]) / 0.1)), int(round((x - sf.xs[0]) / 0.1)))   # noqa: E731
    assert likelihood[i(2, 2)] == pytest.approx(likelihood[i(2, -2)], rel=1e-6)
    assert likelihood[i(2, 2)] > 100 * likelihood[i(0, 0)]


def test_camera_floor_limits_how_much_one_sighting_counts():
    a = SimpleNamespace(type="POSITION", confidence=0.9, position=np.array([2.0, 2.0, 0.0]), covariance=np.eye(3) * 0.04)
    likelihood = core.camera_likelihood(core.detections_to_map([a], np.eye(4)), floor=0.05)
    i = lambda x, y: (int(round((y - sf.ys[0]) / 0.1)), int(round((x - sf.xs[0]) / 0.1)))   # noqa: E731
    assert likelihood[i(-2, -2)] == pytest.approx(0.05)
    assert likelihood[i(2, 2)] == pytest.approx(1.0, rel=0.05)


def test_low_confidence_and_bearing_only_detections_are_dropped():
    weak = SimpleNamespace(type="POSITION", confidence=0.2, position=np.zeros(3), covariance=np.eye(3))
    bearing = SimpleNamespace(type="BEARING", confidence=0.9, position=np.zeros(3), covariance=np.eye(3))
    assert core.detections_to_map([weak, bearing], np.eye(4)) == []
    assert core.camera_likelihood([]) is None


def test_camera_miss_lowers_only_the_view():
    miss = core.camera_miss_likelihood((0.0, 0.0), 0.0, math.radians(60), p_detect=0.5, max_range=3.0)
    i = lambda x, y: (int(round((y - sf.ys[0]) / 0.1)), int(round((x - sf.xs[0]) / 0.1)))   # noqa: E731
    assert miss[i(2.0, 0.0)] == pytest.approx(0.5)      # ahead, in range
    assert miss[i(-2.0, 0.0)] == 1.0                    # behind
    assert miss[i(5.0, 0.0)] == 1.0                     # too far
    assert miss[i(1.0, 1.5)] == 1.0                     # outside the 60 deg view


def test_optical_heading_of_forward_camera():
    optical_to_base = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
    yaw = math.radians(30)
    base = np.eye(4)
    base[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    assert core.optical_heading(base @ optical_to_base) == pytest.approx(yaw)


def test_occupancy_values_scale_with_uniform():
    belief = np.full((10, 10), 1 / 100)
    assert np.all(core.to_occupancy_values(belief, 20) == 5)


def test_weak_polo_bearing_is_used_but_counts_less_than_a_strong_one():
    def polo(confidence):
        return SimpleNamespace(keyword="polo", type="keyword", azimuth=math.radians(30),
                               azimuth_std=math.radians(8), confidence=confidence)

    assert sound_observation(polo(0.23)) is None                     # Sid's default cutoff, 0.5
    assert sound_observation(polo(0.10), min_confidence=0.15) is None
    peaks = {}
    for confidence in (0.23, 0.9):
        obs = sound_observation(polo(confidence), min_confidence=0.15)
        likelihood, bearing = core.audio_map_likelihood(obs, (0.0, 0.0), 0.0, min_confidence=0.15)
        assert likelihood is not None and bearing == pytest.approx(math.radians(30))
        fusion = sf.BeliefMapFilter(diffusion_amount=0.0)
        fusion.update(audio=likelihood)
        s = core.summarise(fusion.belief)
        assert abs(math.atan2(s["peak_xy"][1], s["peak_xy"][0]) - math.radians(30)) < math.radians(10)
        peaks[confidence] = s["peak_ratio"]
    assert 1.0 < peaks[0.23] < peaks[0.9]                           # weak evidence, same direction


# ---- radar (LD2450) -------------------------------------------------------------------------------
def _cell(x, y):
    return int(round((y - sf.ys[0]) / 0.1)), int(round((x - sf.xs[0]) / 0.1))


def test_radar_targets_go_through_the_mount_and_drop_out_of_range():
    yaw = math.radians(90)                       # radar facing map +y, at (1, 0)
    radar_to_map = np.eye(4)
    radar_to_map[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    radar_to_map[:2, 3] = [1.0, 0.0]
    out = core.radar_targets_to_map([(2.0, 0.5), (0.1, 0.0), (7.0, 0.0), (math.nan, 1.0)], radar_to_map,
                                    min_range=0.3, max_range=6.0)
    assert len(out) == 1
    assert out[0] == pytest.approx([0.5, 2.0])  # 2 m out (map +y), 0.5 m to the radar's left (map -x)


def test_radar_tracks_keep_steady_people_and_drop_ghosts():
    rng = np.random.default_rng(0)
    frames = []
    for k in range(50):
        targets = [np.array([2.0, 1.0]) + rng.normal(0, 0.05, 2)]           # always there
        if k % 2 == 0:
            targets.append(np.array([3.0, -1.5]) + rng.normal(0, 0.05, 2))  # half the frames
        if k == 7:
            targets.append(np.array([-1.0, 3.0]))                           # one-frame ghost
        frames.append(targets)
    frames += [[] for _ in range(10)]                                       # nobody for a second
    tracks = core.radar_tracks(frames, cluster_radius=0.5, min_fraction=0.3)
    assert len(tracks) == 2
    assert tracks[0][0] == pytest.approx([2.0, 1.0], abs=0.05) and tracks[0][1] == pytest.approx(50 / 60)
    assert tracks[1][0] == pytest.approx([3.0, -1.5], abs=0.05) and tracks[1][1] == pytest.approx(25 / 60)
    assert core.radar_tracks([[], [], []]) == []
    assert core.radar_tracks([]) == []


def test_radar_likelihood_counts_less_than_a_camera_sighting():
    tracks = [(np.array([2.0, 1.0]), 0.9)]
    radar = core.radar_likelihood(tracks, std_m=0.3, floor=0.2)
    assert radar[_cell(2.0, 1.0)] == pytest.approx(1.0, rel=0.05)
    assert radar[_cell(-2.0, -2.0)] == pytest.approx(0.2)
    assert core.radar_likelihood([]) is None
    fusion = sf.BeliefMapFilter(diffusion_amount=0.0)
    used = fusion.update(radar=radar)[1]
    assert used == ["radar"]
    s = core.summarise(fusion.belief)
    assert np.hypot(*(np.array(s["peak_xy"]) - [2.0, 1.0])) < 0.15
    assert 4.0 < s["peak_ratio"] / (fusion.belief[_cell(-2.0, -2.0)] * fusion.belief.size) < 6.0


def test_radar_and_polo_together_localise_the_child():
    fusion = sf.BeliefMapFilter(diffusion_amount=0.0)
    child = np.array([3.0, 2.0])
    event = SimpleNamespace(keyword="polo", type="keyword", azimuth=math.atan2(child[1], child[0]),
                            azimuth_std=math.radians(10), confidence=0.8)
    likelihood, _ = core.audio_map_likelihood(sound_observation(event), (0.0, 0.0), 0.0)
    fusion.update(audio=likelihood)
    # radar sees the child and a bystander off the Polo bearing: the bearing picks the child
    tracks = [(child + 0.1, 0.8), (np.array([2.0, -2.0]), 0.8)]
    fusion.update(radar=core.radar_likelihood(tracks))
    s = core.summarise(fusion.belief)
    assert np.hypot(*(np.array(s["peak_xy"]) - child)) < 0.4


def test_radar_miss_lowers_belief_inside_its_view_only():
    miss = core.camera_miss_likelihood((0.0, 0.0), 0.0, math.radians(120), p_detect=0.3,
                                       min_range=0.3, max_range=5.0)
    assert miss[_cell(2.0, 0.0)] == pytest.approx(0.7)
    assert miss[_cell(1.0, 1.5)] == pytest.approx(0.7)      # 56 deg off axis: inside +-60
    assert miss[_cell(-2.0, 0.0)] == pytest.approx(1.0)     # behind
    assert miss[_cell(0.5, 2.0)] == pytest.approx(1.0)      # 76 deg off axis: outside


# ---- thermal (OAK Thermal, placed with the RealSense depth) ---------------------------------------
def _person(x, y, conf=0.9):
    return SimpleNamespace(type="POSITION", confidence=conf, position=np.array([x, y, 0.0]),
                           covariance=np.eye(3) * 0.04)


def test_window_evidence_picks_people_miss_or_nothing():
    assert core.window_evidence([]) == ("none", None)
    empty = [{"people": [], "seen": 0, "id": k} for k in range(3)]
    kind, frame = core.window_evidence(empty)
    assert kind == "miss" and frame["id"] == 2                       # "nobody" in the last view
    weak = {"people": core.detections_to_map([_person(2.0, 0.0, 0.5)], np.eye(4)), "seen": 1, "id": "weak"}
    strong = {"people": core.detections_to_map([_person(2.0, 0.0, 0.9)], np.eye(4)), "seen": 1, "id": "strong"}
    kind, frame = core.window_evidence(empty + [weak, strong, weak])
    assert kind == "people" and frame["id"] == "strong"              # view etc. from the best sighting
    (xy, cov, conf), = frame["people"]                                # one person, seen 3 times
    assert np.allclose(xy, (2.0, 0.0)) and conf == pytest.approx((0.5 + 0.9 + 0.5) / 3)


def _frame(*people):
    return {"people": core.detections_to_map([_person(x, y, c) for x, y, c in people], np.eye(4)), "seen": len(people)}


def test_one_confident_outlier_frame_does_not_win_over_a_steady_person():
    # 8 Dec fusion check: thermal had the person at (0.94, 0.48) in 61 % of frames, and one confident
    # box on background depth at (1.98, -0.21) used to be the whole update
    frames = [_frame((0.94 + 0.02 * (k % 3), 0.48, 0.6)) for k in range(12)] + [_frame((1.98, -0.21, 0.94))]
    frames += [_frame() for _ in range(6)]
    kind, frame = core.window_evidence(frames)
    (xy, _, conf), = frame["people"]
    assert kind == "people" and np.hypot(xy[0] - 0.96, xy[1] - 0.48) < 0.05 and conf == pytest.approx(0.6)


def test_two_steady_people_are_both_kept_strongest_first():
    frames = [_frame((1.0, 0.3, 0.9), (4.9, 0.9, 0.7)) for _ in range(8)] + [_frame((1.0, 0.3, 0.9))] * 4
    frame = core.consistent_people(frames)
    assert [tuple(np.round(xy, 2)) for xy, _, _ in frame["people"]] == [(1.0, 0.3), (4.9, 0.9)]
    assert frame["fractions"] == pytest.approx([1.0, 8 / 12])


def test_a_brief_sighting_still_counts_when_nothing_is_steady():
    frames = [_frame() for _ in range(20)] + [_frame((3.0, -1.0, 0.8))] * 2
    (xy, _, _), = core.consistent_people(frames)["people"]
    assert np.allclose(xy, (3.0, -1.0))


def test_window_evidence_box_without_depth_is_neither_a_person_nor_a_miss():
    frames = [{"people": [], "seen": 0}, {"people": [], "seen": 1}]   # one box, BEARING only
    assert core.window_evidence(frames) == ("unplaced", None)


def test_thermal_counts_less_than_the_camera_but_picks_the_warm_person():
    camera = core.camera_likelihood(core.detections_to_map([_person(2.0, 2.0), _person(2.0, -2.0)], np.eye(4)),
                                    floor=0.05)
    thermal = core.camera_likelihood(core.detections_to_map([_person(2.0, -2.0)], np.eye(4)), floor=0.2)
    assert thermal[_cell(-2.0, -2.0)] == pytest.approx(0.2)
    assert thermal.max() / thermal.min() < camera.max() / camera.min()
    fusion = sf.BeliefMapFilter(diffusion_amount=0.0)
    fusion.update(visual=camera)                 # two people: a poster / reflection and the child
    fusion.update(visual=thermal)                # only one of them is warm
    s = core.summarise(fusion.belief)
    assert np.hypot(s["peak_xy"][0] - 2.0, s["peak_xy"][1] + 2.0) < 0.15


def test_thermal_miss_with_the_thermal_view():
    h_fov = math.radians(85)
    miss = core.camera_miss_likelihood((0.0, 0.0), 0.0, h_fov, p_detect=0.3, min_range=0.5, max_range=3.5)
    assert miss[_cell(2.0, 0.0)] == pytest.approx(0.7)
    assert miss[_cell(1.0, 1.5)] == pytest.approx(1.0)      # 56 deg off axis: outside +-42.5
    assert miss[_cell(4.5, 0.0)] == pytest.approx(1.0)      # beyond the depth range


def test_not_here_lowers_the_belief_around_a_ruled_out_person_only():
    fusion = sf.BeliefMapFilter(diffusion_amount=0.0)
    det = SimpleNamespace(type="POSITION", confidence=0.9, position=np.array([2.0, 1.0, 0.0]),
                          covariance=np.eye(3) * 0.04)
    fusion.update(visual=core.camera_likelihood(core.detections_to_map([det], np.eye(4)), floor=0.05))
    assert np.hypot(*(np.array(core.summarise(fusion.belief)["peak_xy"]) - [2.0, 1.0])) < 0.2
    likelihood = core.not_here_likelihood((2.0, 1.0), radius=1.0, keep=0.05)
    assert likelihood.min() == pytest.approx(0.05) and likelihood.max() == pytest.approx(1.0)
    fusion.update(visual=likelihood)
    peak = np.array(core.summarise(fusion.belief)["peak_xy"])
    assert np.hypot(*(peak - [2.0, 1.0])) > 0.7              # the peak has left the ruled-out person


def test_drop_near_leaves_out_people_at_ruled_out_spots():
    people = [(np.array([2.0, 1.0]), None, 0.9), (np.array([-1.0, 3.0]), None, 0.8)]
    kept = core.drop_near(people, [(2.2, 0.8)], 1.0)
    assert len(kept) == 1 and kept[0][2] == 0.8
    assert core.drop_near(people, [], 1.0) == people
    tracks = [(np.array([2.5, 1.0]), 0.9)]                    # radar tracks: (xy, fraction)
    assert core.drop_near(tracks, [(2.0, 1.0)], 1.0) == []


# ---- 9 Dec: Polo agreement, thermal bearing, camera weight ------------------------------------------
def test_polo_bearings_agree_from_the_same_spot_or_when_they_cross():
    deg = math.radians
    assert core.bearings_agree((0, 0), deg(10), (0, 0), deg(25))                  # same spot, 15 deg apart
    assert not core.bearings_agree((0, 0), deg(48), (0.2, 0.3), deg(-40))         # 9 Dec 21:39: 88 deg apart
    assert core.bearings_agree((0, 0), deg(45), (3, 0), deg(120))                  # cross at about (2.1, 2.1)
    assert not core.bearings_agree((0, 0), deg(45), (3, 0), deg(-60))             # point away from each other


def test_a_wider_polo_pulls_the_belief_less():
    def peak(std_deg):
        event = SimpleNamespace(keyword="polo", type="keyword", azimuth=0.5, azimuth_std=math.radians(std_deg),
                                confidence=0.9)
        likelihood, _ = core.audio_map_likelihood(sound_observation(event), (0, 0), 0.0)
        b = likelihood / likelihood.sum()
        return b.max() * b.size
    assert peak(15) < 0.8 * peak(10)


def _bearing_frame(angle, origin=(0.0, 0.0), std=math.radians(3)):
    return {"people": [], "seen": 1, "bearings": [(origin, angle, std, 0.8)]}


def test_steady_bearing_keeps_the_direction_seen_most():
    frames = [_bearing_frame(0.50), _bearing_frame(0.52), _bearing_frame(0.49), _bearing_frame(-1.0),
              {"people": [], "seen": 0, "bearings": []}]
    b = core.steady_bearing(frames)
    assert b["angle"] == pytest.approx(0.503, abs=0.01) and b["fraction"] == pytest.approx(0.6)
    assert core.steady_bearing([_bearing_frame(0.5)] + [{"people": [], "bearings": []}] * 9) is None   # one flicker


def test_thermal_bearing_wedge_raises_belief_along_it_only():
    likelihood = core.bearing_likelihood((0.0, 0.0), 0.0, math.radians(3), 0.5, 5.0, floor=0.3)
    assert likelihood[_cell(3.0, 0.0)] == pytest.approx(1.0, abs=0.01)      # on the bearing, in range
    assert likelihood[_cell(3.0, 2.0)] == pytest.approx(0.3, abs=0.01)      # off to the side
    assert likelihood[_cell(5.9, 0.0)] == pytest.approx(0.3, abs=0.01)      # beyond max range
    assert likelihood[_cell(0.2, 0.0)] == pytest.approx(0.3, abs=0.01)      # too close


def test_camera_floor_0_02_lets_one_sighting_localise_after_a_polo():
    """9 Dec 21:58: after a Polo wedge, the camera saw the child but the belief near them stayed under
    the planner's 25 % (approach), so the robot explored on. At ~50x (floor 0.02) one sighting is
    enough; at ~20x (0.05, the old value) it is not. On the demo grid (search_demo.yaml)."""
    core.configure(-6.0, 10.0, -8.0, 8.0, 0.05)

    def mass_after_one_sighting(floor):
        fusion = sf.BeliefMapFilter(diffusion_amount=0.01)
        event = SimpleNamespace(keyword="polo", type="keyword", azimuth=math.radians(5),
                                azimuth_std=math.radians(10), confidence=1.0)
        audio, _ = core.audio_map_likelihood(sound_observation(event), (0, 0), 0.0)
        fusion.update(audio=audio)
        fusion.update(visual=core.camera_likelihood([(np.array([4.9, 0.9]), np.eye(2) * 0.04, 0.85)], floor=floor))
        return core.summarise(fusion.belief, 0.75)["mass_near_peak"]
    assert mass_after_one_sighting(0.02) >= 0.25 > mass_after_one_sighting(0.05)
