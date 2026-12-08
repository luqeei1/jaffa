# Why Marco does not drive to a detected person (diagnosis, 8 Dec 2026)

Run analysed: `slam/runs/20261208_152836_demo` (bag, `nav_goals.csv`, `trajectory.csv`, `console.log`,
Nav2 and search node logs in `~/.ros/log`). Compared with earlier runs from 17 Nov to 8 Dec.
Diagnosis only: no code was changed and the robot was not driven.

Symptom: 15 Nav2 goals, 14 cancelled, 1 aborted, none reached. The round ended "found" only when a
person stood 1.5 m in front of the camera, and the face was never checked.

## Summary

The fused odometry (`odom_fusion.py`) gives a heading that turns the wrong way. The gyro's yaw rate
reaches `base_link` with its sign flipped, because the IMU frame is not flipped for the upside-down
lidar mount. That single fault causes most of what we saw:

- Nav2 thinks every turn goes backwards, so it holds turn commands at 0.05–0.15 rad/s.
- The robot's believed heading in the map was off by a median of about 40°, at times nearly 180°.
- Camera people and Polo bearings are placed in the wrong spots, so the belief never concentrates.
- Lidar clouds are smeared during turns, which adds stray obstacles to `/map` and the costmaps.

The fault started with the upside-down mount on **3 Dec**, not with the wheel + gyro odometry on 8 Dec.
It is also why RKO-LIO has been unreliable since then. The 8 Dec change made it total, because the fused
odometry takes its heading from the gyro alone.

The second big cause is CPU saturation, which makes Nav2 time out and starves the face check of frames.

## How the heading was checked

`/scan` is built in `base_link` straight from the raw lidar cloud, so it does not depend on any
odometry. Matching each scan against the one about 1 s earlier (2D ICP) gives how far the robot really
turned. Every other heading source was compared with that.

## Root causes, ranked by impact

### 1. Gyro yaw rate has the wrong sign — CONFIRMED

Evidence:

- **Against the lidar, over 103 clear turns (> 5° in 1 s) in this run:**

  | Source | Same direction as lidar | Correlation | Size vs lidar |
  |---|---|---|---|
  | `/cmd_vel` | 100 % | +0.98 | – |
  | Wheel odometry `/odom` | 100 % | +0.98 | 0.85 |
  | Fused odometry (TF `odom → base_link`) | **0 %** | **−0.98** | 0.84 |
  | RKO-LIO | 82 % | +0.37 | 0.59 |

  Runs 14:53 and 15:12 the same day give the same result (fused 0 %, correlation −0.97).
- **The TF tree.** `base_link → unilidar_imu` has no flip (roll 0.03 rad); the 180° roll sits on
  `unilidar_imu → unilidar_lidar`. The IMU and the lidar are in the same rigid housing, so if the
  cloud needs flipping, so does the gyro. `odom_fusion.py:207` uses the TF correctly; the TF itself is
  wrong for the gyro.
- **map → odom.** RTAB-Map's yaw correction drifted from 0° to −294° over the run. It corrects only
  every 2.6 s (median), and between corrections the heading error grows at twice the turn rate.
- **RKO-LIO since 3 Dec.** Using `trajectory.csv`, RKO-LIO heading vs wheels:
  - 17–30 Nov (lidar upright): same direction 93–100 % of turns, correlation about +0.9, size about 0.95.
  - From 3 Dec (upside down): correlation −0.36 to +0.59, including the 8 Dec 00:38 run that ended 18 m off.
  - This run: RKO-LIO reset 158 times with "ICP found no correspondences".
- **Turn commands held down.** Regulated Pure Pursuit limits its turn command to the *measured*
  turn rate ± `max_angular_accel` × dt (1.5 × 0.1 = 0.15 rad/s). Nav2 reads the measured rate from
  `/odometry/fused`, which is inverted:
  - When fused reported 0 rad/s, the command was exactly 0.150.
  - When fused reported turning the other way at 0.05–0.10 rad/s, the command fell to about 0.08.
  - The P3-AT barely moves at those rates: commands of 0.12–0.20 rad/s left the wheels still 51 % of the time.
  - Across all 15 goals the robot rotated 798° and travelled 2.2 m. Hence the two
    "Failed to make progress" errors (0.3 m needed in 15 s).

### 2. CPU saturation — CONFIRMED

- Load average 35 on 6 cores. Cores 3–5 sat at a median of 100 %: they run all of Nav2 (niced +5)
  together with Foxglove, the bag recorder, YOLO, thermal, belief, search and audio.
- The Jetson is in 25 W mode: CPU capped at 1344 of 1728 MHz.
- `odom_fusion.py` used 72 % of a core handling the 750 Hz IMU in Python, and still dropped IMU messages
  (329 to 5022 per 5 s, against about 3750 expected). RKO-LIO, which no longer drives the pose, used 20 %.
- Nav2 effects:
  - 357 overruns of the behaviour tree's 100 Hz tick.
  - 13 timeouts waiting for `compute_path_to_pose` to accept a goal (`default_server_timeout: 20` ms),
    plus timeouts on spin, backup, wait and the costmap-clearing services.
  - The planner ran at 1.2–1.6 Hz instead of 5 Hz.
  - The search's "recovery #3" at 15:32:26 came 0.2 s after one of these timeouts. Many of the run's
    27 recoveries were probably caused by load, not real obstacles, and each one ate into the 10 s
    driving window.

## Likely causes

### 3. The planner never chose "approach" — behaviour confirmed, cause likely

- Approach needs ≥ 25 % of the belief within 0.75 m of the peak (`localised_mass`). That never happened.
  The highest was 0.216, and at that moment the peak was at (−1.05, −7.6), at the edge of the grid.
  Every move was "explore: belief spread out".
- Camera and thermal people (which agree with each other at each stop) landed all over the map:
  (1.3, −0.5), (−2.1, −2.3), (−2.8, −0.7), (1.9, 0.6), (2.2, −0.8), while the robot moved about 1 m.
  Re-projected with the wheel heading, nearly all detections between 15:34 and 15:37 fall at
  x 0.7–2.1, y −0.3 to −0.9.
- Polo bearings with confidence 1.00 pointed −93°, −152°, +114°, +169°, −99°, −72° in the map.
- **Caveat.** An offline replay of the camera and Polo evidence through `belief_core` (no misses or
  radar, so rough) shows:
  - Camera evidence alone: maximum mass 0.45 with the corrected heading, 0.29 as logged.
  - With Polo added, neither version stays above 0.25.
  - Polo and the camera also disagreed *within* single stops, where heading error cannot matter.

  So fixing the heading may not be enough on its own. Polo direction quality, or the microphone TF
  (`base_link → mic_array_link` has a 180° yaw), is an open question.

### 4. Stray obstacles in `/map` and the costmaps — partly caused by 1, likely

- While the robot stood still for the first 216 s, 6 % of occupied `/map` cells were in blobs of one or
  two cells. Once it started turning, this rose to 26–36 %.
- Global costmap cells at lethal or inscribed cost rose from 26 % to 53–63 % of known cells.
- Mechanism: `lidar_deskewing` and the 1 s `point_cloud_assembler` both work in the `odom` frame
  (`slam.launch.py:46-51`). With the heading inverted, every turn is smeared by twice its angle before
  RTAB-Map sees it.
- Many November maps already had 10–60 % small blobs, so this is not the only source.

### 5. Face check got no frames — behaviour confirmed, cause likely CPU

- `face_node` received nothing on `/marco/person/color` in 8 s. `face_unavailable_found: true` then
  declared "found" without a face check.
- This is intermittent, not a wiring fault:
  - 7 Dec evening: 15 checks in 7 s.
  - 8 Dec 15:16: 15 checks took 40 s, with gaps over 1 s.
  - This run: 0 checks in 8 s.
- Each frame is a 0.9 MB raw image through cores that are at 100 %.

## Ruled out or minor

| Suspect | Finding |
|---|---|
| Collision monitor slowdown (PolygonSlow, 40 %) | `/cmd_vel_nav_safe` equalled `/cmd_vel_smoothed` in every sample. The search's 15:37:38 "held by the collision monitor" message is not borne out by the bag. |
| 10 s driving limit | A time budget, not a cause of slow turning. The 14 "CANCELED" statuses are the search stopping to sense, as designed. |
| Velocity smoother | Minor: lowers the median turn command from 0.19 to 0.13 rad/s. |
| Lidar packet drops | 0 drops in `lidar_watch.log`. |
| `/scan` latency | About 0.26 s old, inside the 0.3 s transform tolerance. |

## Proposed fixes and tests

### Test first: IMU signs (5 minutes, done by hand)

This decides which heading fix is right, and the other issues cannot be judged until the heading is fixed.

1. Start only the lidar and the robot base:
   `ros2 launch p3at_real lidar.launch.py lidar_upside_down:=true` plus p2os.
2. Record `/unilidar/imu /odom /scan /tf_static`.
3. With the robot still, read `/unilidar/imu` `linear_acceleration.z`.
4. With teleop, turn slowly left (anticlockwise seen from above) for about 3 s.

Expected: `/odom` `angular.z` > 0 and `/unilidar/imu` `angular_velocity.z` **< 0**. A negative gyro z
confirms the sign fault.

The accelerometer reading decides the fix. The 3 Dec note in `lidar.launch.py` says it reads +9.8 on z
upside down. If that is true while the gyro is inverted, the driver reports accel and gyro in
inconsistent frames.

### Fixes

| # | Fix | Test that confirms it |
|---|---|---|
| 1a | If accel z reads about −9.8 (the IMU frame is flipped like the cloud): in `slam/src/p3at_real/launch/lidar.launch.py:56-64`, put the 180° roll on `base_link → unilidar_imu` and remove it from `unilidar_imu → unilidar_lidar`. This fixes RKO-LIO too. | Scan-matching sign test on the next bag: TF `odom → base_link` turns the same way as the lidar in ≥ 95 % of turns, correlation ≥ +0.9. RKO-LIO resets near 0. |
| 1b | If accel z reads +9.8: negate only the yaw rate in `slam/src/p3at_real/scripts/odom_fusion.py:207`, behind a new parameter declared at lines 168-171. Add a warning when gyro and wheel turn rates disagree in sign during turns. | Same sign test. In a Nav2-only drive, the map → odom yaw stays within about ±20°. |
| 2 | Raise `default_server_timeout` from 20 to about 200 (`nav2_params.yaml:21`). Move `odom_fusion` to C++ (for example `robot_localization` with only the gyro yaw rate and the wheel speed). Do not start RKO-LIO during demos (`odometry.launch.py`). Consider a higher `nvpmodel` power mode. | `bt_navigator` log has no "Timed out while waiting for action server"; planner runs at ≥ 4 Hz; cores 3–5 median below 85 % in `resources.csv`. |
| — | Slow turning: no change needed once 1 is fixed. | Pure-rotation median turn command ≥ 0.4 rad/s; `goto_point.py` reaches a goal that needs a 90° turn. |
| 3 | Re-test after 1 before changing anything. If the search is still stuck in explore, revisit `localised_mass` and camera weighting (`marco_search/config/search_demo.yaml:169`, `marco_search/marco_search/planner.py:179`). | Stand 2 m to the robot's left at the start pose and say "Polo": expect "POLO: bearing ≈ +90 deg in map" (± 15°). A person standing still appears within 0.5 m at consecutive stops. |
| 4 | Follows from 1. | Small-blob share in `/map` stays below about 15 % after turning; global lethal share stays near 26 %. |
| 5 | Set `face_unavailable_found: false` (`marco_search/config/search_demo.yaml:151`). Send smaller, cropped or compressed frames (`marco_search/marco_search/person_node.py:229-230`). | `ros2 topic hz /marco/person/color` ≥ 2 Hz during a check; `face_node` logs ≥ 3 checks within 8 s. |

## Corrections to the earlier analysis

- **Heading sign:** stronger than first reported. Against the lidar it is 100 % vs 0 %, not 92 % vs 9 %.
  It does explain RKO-LIO, and it began on 3 Dec, not 8 Dec.
- **Slow turning:** RPP's acceleration limit is the mechanism, but only because it is fed the inverted
  turn rate. PolygonSlow is ruled out, and the 10 s limit does not cause slow turning.
- **Not mentioned before:** CPU saturation and the timeouts that look like recoveries; deskewing and
  cloud assembly in `odom` doubling the smear; `odom_fusion` dropping IMU messages; Polo disagreeing
  with the camera within a single stop.
- **8 Dec bags:** the 00:38 bag is corrupt (its database is malformed). The 14:10 and 14:53 bags have no
  `metadata.yaml` and have to be read straight from SQLite.
