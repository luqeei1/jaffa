# Marco search demo: results, 10 Dec 2026

11 demo runs on the P3-AT, 19:57 to 23:48 UTC, on branch `nav-cpu-fixes`.
Every run was in the Jetson's 25W power mode (CPU capped at 1.34 GHz).

## What is in this folder

- `runs.csv`: one row per run with the numbers in the table below.
- One folder per run, holding the small files only:
  - `nav_goals.csv`: one row per Nav2 goal.
  - `trajectory.csv`: SLAM, lidar and wheel poses at 5 Hz.
  - `resources.csv`: CPU, RAM, temperature and power.
  - `map2d.pgm` / `.yaml`: the 2D map.
  - `search_manager.log`, `audio_node.log`, `belief_node.log`, `face_node.log`: the node logs, copied from `~/.ros/log`.

The bags and `rtabmap.db` files (about 1 GB for the day) are not here. They stay on the Jetson in `~/jaffa/slam/runs/<run>/`.

## Runs

| Run (UTC) | Search time | Result | Stops | Marco calls | Polos counted | Polo rejected (low conf) | Face checks | Driven (m) | CPU mean |
|---|---|---|---|---|---|---|---|---|---|
| 19:57 | – | robot stack only, no search | 0 | 0 | 0 | 0 | 0 | 0 | 16 % |
| 21:58 | 2:00 | stopped | 7 | 3 | 1 | 0 | 1 | 3.7 | 73 % |
| 22:02 | 1:40 | stopped | 6 | 2 | 0 | 1 | 1 | 0.0 | 63 % |
| 22:07 | 3:46 | **FOUND** (face match) | 12 | 7 | 1 | 0 | 1 | 12.4 | 52 % |
| 22:18 | 4:20 | **FOUND** (face match) | 11 | 7 | 1 | 0 | 1 | 3.8 | 52 % |
| 22:30 | 1:20 | ended without a stop command | 7 | 4 | 0 | 1 | 0 | 4.9 | 67 % |
| 22:35 | 2:50 | stopped | 8 | 6 | 0 | 0 | 0 | 0.3 | 65 % |
| 22:42 | 7:10 | stopped (person 1.2 m away at +89°, not looked at) | 23 | 16 | 8 | 0 | 2 | 14.3 | 76 % |
| 23:13 | – | fast-turn test; `search_manager` crashed (since reverted) | 2 | 0 | 0 | 0 | 0 | 0 | 77 % |
| 23:36 | 1:20 | stopped | 6 | 3 | 0 | 0 | 1 | 0.7 | 53 % |
| 23:41 | 4:16 | stopped during face check (person seen 1.5 m ahead) | 16 | 12 | 3 | 0 | 1 | 9.0 | 62 % |

**Totals (10 search runs):**
- 2 found by face match.
- 60 Marco calls, 14 Polos counted. Around 1 in 4 calls got a counted Polo.
- 2 Polos dropped only because Vosk was unsure (below 0.6).
- Audio overflows (samples lost): 356 at 22:18 and 392 at 22:42. The other runs were stopped before the count was printed.

## Last run (23:41) in detail: everything the audio heard

Times are from the start of the round. Directions are map bearings. The person ended up at about (−1.4, 5.4) on the map.

| Time | Heard | Counted | Direction | Person's direction | Error |
|---|---|---|---|---|---|
| 0:30 | "Polo" (1.00) | yes | 127° | 104° (5.5 m) | 23° |
| 1:46 | sound, no word | no | 10° | 100° | noise |
| 2:24 | "marco" (0.57) | no | 137° | 129° (3.3 m) | 8°: probably a misheard Polo |
| 3:02 | "Polo" (1.00), loudest | yes | 71° | 150° (2.4 m) | 79°: one mic pair dropped, likely an echo |
| 3:37 | "Polo" (0.90) | yes | 172° | 175° (2.6 m) | 3° |

- Every Polo came after the **second** Marco call.
- About 1 minute went to turning toward a 5.5 m detour. Nav2 turns in place at about 0.1 rad/s, and the 10 s drive limit cut each turn short three times.
- The face check got 10 × "no face in view" at 1.5 m, then the operator stopped the run.
- `/radar/targets`: 0 messages. The radar sent nothing all day.

## Changes made today (all on `nav-cpu-fixes`)

1. **`0245e60` Thermal calibration refit.**
   - The thermal lens is about 25 cm down, 12 cm left and 2 cm back of the colour lens.
   - It was fitted from 7 `align_view` snapshots.
   - The no-depth bearing test allows 6° (was 5°).
2. **`a69119a` Audio.**
   - **Input buffer:** the mic input buffer went from the default "low" (a few tens of ms) to 250 ms (`latency=0.25`), so a busy CPU loses fewer samples.
   - **Polo cutoff:** the Vosk keyword cutoff for Polo went from 0.6 to 0.5 (`polo_kws_min_conf`). To restore the old cutoff, pass `polo_kws_min_conf:=0.6`.
   - **First run with both (23:41):** no false Polos, and no Polo dropped for low confidence.
3. **Tried and reverted:** fast in-place turns plus "face the evidence". Turns always ran in careful mode because the robot's own body shows at about 0.56 m on `/scan`. A name clash also crashed `search_manager` (run 23:13).

## Open items

- Run in MAXN mode (`sudo nvpmodel -m 2 && sudo jetson_clocks`), then check the audio overflow count. Stop runs with `q` so the count gets printed.
- Face check at 1.4–1.5 m often sees no face.
- Turn toward the last Polo direction after hearing it (it currently isn't, see 22:42).
- The radar sends no data.
- Record `/marco/belief/markers` and `/marco/search/markers` in the bag for better replays.
