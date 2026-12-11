# Marco – audio subsystem (Ahmad)

Marco's ears and voice: a ReSpeaker XVF3800 4-mic USB array used for sound
direction finding, "Marco"/"Polo" keyword spotting and voice playback.
This folder is the audio part of the group repo.

It is two things at once: a set of stand-alone Python scripts for recording and testing
(sections 1 to 9, Windows, no ROS), and a ROS 2 Humble package that runs the same code on the
robot (sections 10 to 12). **To run it on the robot's Jetson, follow
[`docs/JETSON_RUNSHEET.md`](docs/JETSON_RUNSHEET.md).**

## Folder layout

```
marco_audio/
├── README.md
├── requirements.txt
├── requirements-sim.txt  extra package for sim/ only
├── package.xml, setup.py, setup.cfg, resource/   make this folder a ROS 2 package (section 10)
├── marco_audio/            the ROS 2 nodes
│   ├── audio_node.py       Marco's ears: publishes one SoundEvent message per sound
│   └── speech_node.py      Marco's voice: plays a clip when asked
├── launch/
│   └── marco_audio.launch.py  starts both nodes and the board's transform (section 11)
├── clips/                  the four voice clips speech_node plays (section 10)
├── test/                   checks for the nodes and the launch file, no ROS needed
├── tools/                  stand-alone scripts, no ROS needed
│   ├── mic_array.py        shared constants: sample rate, channel map, mic positions
│   ├── check_device.py     finds the board, checks 6 ch @ 16 kHz can be opened
│   ├── record.py           records all 6 channels to .npy + .wav
│   ├── analyse_clap.py     measures mic-to-mic delays and a direction from a clap
│   ├── simulate_clap.py    makes a fake clap from a known angle, to test the analysis
│   ├── chip_doa.py         reads the chip's own direction estimates over USB
│   ├── measure_directions.py  guided test: board turned to 8 angles, N claps each
│   ├── analyse_directions.py  error per method and direction -> results.csv, plot
│   ├── make_angle_guide.py rebuilds angle_guide.pdf
│   ├── doa_phat.py         GCC-PHAT, robust least-squares fit, SRP-PHAT, SoundEvent fields
│   ├── test_doa_phat.py    self-tests for doa_phat.py (ideal delays, no hardware)
│   ├── analyse_phat_session.py  all methods on a measure_directions session -> results_phat.csv
│   ├── live_doa.py         live direction finder: every method + chip, saves each run, --replay
│   ├── keyword_spotter.py  tells the words "marco" and "polo" from every other sound (Vosk)
│   ├── export_clips.py     small clips.npz of a run's sounds, to share or send for checking
│   ├── voice_rescore.py    before/after table of the voice window for the words of a saved run
│   └── make_placeholder_clips.py  writes beeps over the four clips (only to test without the voice)
├── sim/                    room simulation (pyroomacoustics) to compare the methods
│   ├── benchmark.py        all methods x 4 reverberation times x 24 directions x 1/2 m
│   ├── tune.py             analysis window length and PHAT strength
│   ├── distance.py         error at 1, 2 and 4 m
│   ├── calibration.py      does confidence / azimuth_std match the real errors?
│   ├── explain_figure.py   "why PHAT works" figure for one simulated clap
│   ├── plot_benchmark.py   error vs reverberation figure
│   ├── plot_style.py       shared figure style, one colour per method
│   └── out/                results (.csv, .txt) and figures (.png)
├── docs/
│   ├── JETSON_RUNSHEET.md  step by step on the robot's Jetson, and the interface for other nodes
│   └── references.bib      checked references (BibTeX) for the reports
├── angle_guide.pdf         print at 100%: put the board on it for the direction test
└── recordings/             saved audio and plots (sim_clap_60_analysis.png = expected result)

../marco_audio_msgs/        the SoundEvent message type, a small ROS 2 package of its own
```

## 1. Python setup (Windows)

Install Python 3.10, 3.11 or 3.12 from python.org (tick "Add python.exe to PATH").
The robot will run ROS 2 Humble, which uses Python 3.10, so the code avoids
anything newer than 3.10 supports.

In PowerShell, inside `marco_audio`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # prompt now starts with (.venv)
pip install -r requirements.txt
```

If PowerShell refuses to run the activate script:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

## 2. Check what firmware the board has

```powershell
cd tools
python check_device.py
```

If a ReSpeaker line shows **6** in the `in ch` column and `OK`, it already has the
6-channel firmware - skip to step 4. If it shows **2**, flash it (step 3).

## 3. Flash the 16 kHz 6-channel firmware

1. Download the firmware repo
   <https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY> with
   **Code → Download ZIP** (never right-click "save as" on a .bin: it saves a web
   page, not the file). Find `respeaker_xvf3800_usb_dfu_firmware_v2.1.1_16k6ch.bin`.
2. Download dfu-util 0.11 (`dfu-util-0.11-binaries.tar.xz` from
   <https://dfu-util.sourceforge.net/>), extract it, and add the `win64` folder to `Path`.
   Check with `dfu-util -V`.
3. Plug the board in using the USB-C port next to the 3.5 mm jack, then run `dfu-util -l`.
   If it says `LIBUSB_ERROR_NOT_SUPPORTED`, Windows needs the WinUSB driver on the
   board's DFU interface:
   - Open Zadig → Options → List All Devices → pick the reSpeaker entry.
   - If there are several "(Interface N)" entries, pick the DFU/control one. **Do not**
     replace a driver shown as `usbaudio2` (that's the microphone itself) or
     `usbccgp` (the parent of the whole device).
   - Choose WinUSB → Install Driver → unplug and replug → `dfu-util -l` again.
     You should see two lines: `reSpeaker DFU Upgrade` (alt=1) and `reSpeaker DFU Factory` (alt=0).
4. Flash:
   ```powershell
   dfu-util -R -e -a 1 -D "C:\path\to\respeaker_xvf3800_usb_dfu_firmware_v2.1.1_16k6ch.bin"
   ```
   `-a 1` writes to the Upgrade slot (the Factory slot is the safe backup);
   `-R` resets the board afterwards.
5. Run `python check_device.py` again: it should now show 6 input channels.

Easier alternative: the reSpeaker Console app
(<https://github.com/respeaker/respeaker-console/releases>) bundles dfu-util;
it still needs the Zadig step.

**If something goes wrong:** unplug, hold the Mute button, plug back in (red LED
blinks = Safe Mode), then flash again.

## 4. Record and analyse a clap

Windows settings first (Sound settings → More sound settings → Recording →
reSpeaker → Properties):
- Advanced tab: default format should read **6 channel, 16000 Hz**; tick
  "Allow applications to take exclusive control".
- Turn off any "Audio enhancements".

Lay the board flat, Seeed logo **up** (the mic holes are on that side).

```powershell
python record.py --device <index> --name clap_front
python analyse_clap.py ..\recordings\clap_front.npy
```

Try `--exclusive` on `record.py` if shared mode fails.
Sanity check before trusting real data:

```powershell
python simulate_clap.py --angle 60
python analyse_clap.py ..\recordings\sim_clap_60.npy --true-angle 60
```

## 5. Tap test: which corner is which mic?

The chip reports its own mic coordinates, but nothing says which physical
sound hole is mic 0, or which way round the frame runs. On the cased board the
mic holes are the four small slots near the edge. Snap your fingers 2–3 cm above
one slot (don't touch the board or desk: vibration travels through the circuit
board far faster than through air and reaches all four mics almost at once),
record, analyse, and note "First to hear the clap". Repeat for each slot.

**Result (24 Oct 2026).** Board flat, logo up, seen from above, USB on the right:

```
        mic3 ●───────● mic0          90°
             │       │                ↑
             │       │ ▐ USB    180° ←   → 0°
             │       │                ↓
        mic2 ●───────● mic1          270°
```
(the USB socket sits halfway between the mic0 and mic1 slots)

- **0° points out of the USB edge**, between mic0 and mic1.
- Angles increase **anticlockwise** seen from above (logo side), so 90° is the
  mic0/mic3 side.
- The chip's own coordinate list (`AEC_MIC_ARRAY_GEO`) is **mirrored** relative
  to this view, so `mic_array.py` flips the sign of y. Anything read from the
  chip itself (e.g. its own DOA) needs converting before comparing.
- Evidence: snap above each slot → mic0, mic1, mic2 as labelled (each with the
  diagonal mic last by ≈250 µs); clap opposite the USB → ≈180°; clap from the
  mic0/mic3 side → ≈90°.
- This matches the ROS convention (REP 103: x forward, y left, z up). Mount the
  board logo up with the USB edge facing the robot's front and the angles are
  already in the robot's frame.

## 6. Direction accuracy test (8 directions)

Instead of walking round the board, **turn the board** and clap from one fixed
spot: what matters is the sound's direction relative to the board.

1. Print `angle_guide.pdf` at 100% (check the scale bar is 10 cm). No printer:
   fold a square sheet in half, in half again, then along both diagonals; the
   creases give 8 lines at 45°. Label them as on the PDF (the line pointing at
   you is 0°, then 45°, 90°… going **clockwise**).
2. Centre the board on it, logo up. Sit or stand at the "YOU" edge, about 1 m
   away. Measure the distance once.
3. Check the chip can be read (optional):
   `python chip_doa.py` (Ctrl+C to stop)
4. Dry run without hardware: `python measure_directions.py --simulate`
5. Real run:
   ```powershell
   python measure_directions.py --device <index> --distance 1.0
   python analyse_directions.py ..\recordings\<session folder it prints>
   ```
   For each angle: turn the board, press Enter, clap 3 times about a second
   apart, at board height, same spot every time. It checks it heard 3 claps.
   `<index>` is the WASAPI line marked OK in `check_device.py`. It can change when
   other sound devices are plugged in or out (15 until 5 Nov, then 14).
   Tape the clap spot exactly on the 0° line: a spot a few cm to one side shifts
   every angle the same way (about −3.7° on 28 Oct). `live_doa.py --guide`
   (section 8) runs the same test live.

Output in the session folder: `results.csv` (one row per clap),
`summary.txt` and `direction_test.png`.

## 7. Direction finding with GCC-PHAT and SRP-PHAT (`doa_phat.py`)

`analyse_clap.py` finds each mic pair's delay with plain cross-correlation. That works for
click-like sounds but fails on tonal ones (a ringing clap, a vowel), where the correlation
peak is broad and echoes push it sideways. `doa_phat.py` adds three alternatives:

- **GCC-PHAT** [1]: the same correlation computed in the frequency domain after dividing
  each frequency by its own loudness (phase transform), so every frequency between 300 Hz
  and 6 kHz gets an equal say and the peak stays sharp. Delays are refined to 1/16 sample.
  A least-squares fit turns the 6 pair delays into a direction; `|u|` = cos(elevation).
- **GCC-PHAT robust**: the same fit, but it leaves out a dead or covered mic (weak
  correlation peaks) or a single pair whose delay is a clear outlier.
- **SRP-PHAT** [2]: tries every direction (1° azimuth x 5° elevation) and adds up the six
  GCC-PHAT curves at the delays each direction predicts; the best total wins.

Each method also returns the `SoundEvent` fields `azimuth_std_rad` (precision, from a
per-mic timing-noise model) and `confidence` (0-1: do the delays agree, is `|u|` possible,
are the peaks strong). Check it works:

```powershell
python tools\test_doa_phat.py        # should end with ALL PASSED
```

Use it on a recording (raw mics are channels 2-5). Cut a window from 5 ms before to 2 ms
after the onset: echoes arrive after the direct sound, and one from a nearby wall arrives
within about 2 ms (section 8). `analyse_phat_session.py` still defaults to 30 ms, so add
`--post-ms 2` to it.

```python
import numpy as np, doa_phat as dp
seg = x[onset - 80 : onset + 32, 2:6]      # 5 ms before to 2 ms after, at 16 kHz
r = dp.localise(seg)
print(np.degrees(r["gcc_phat"]["azimuth_rad"]), r["gcc_phat"]["confidence"])
print(np.degrees(r["srp_phat"]["azimuth_rad"]), r["srp_phat"]["confidence"])
```

## 8. Live direction finder (`live_doa.py`)

To view a live audio belief map on Windows, run from the repository root with your ReSpeaker WASAPI device index:

```powershell
python marco_audio/tools/audio_belief_live.py --device 14
```

The viewer defaults to **Vosk Polo recognition**, using `vosk-model-small-en-us-0.15`
at the repository root (or `--model PATH`). Install the optional speech dependency with
`python -m pip install vosk`. The model must be extracted, with `am/final.mdl` inside it.

```powershell
python marco_audio/tools/audio_belief_live.py --device 14 --debug-speech
# Original Ahmad sound detector, without word recognition:
python marco_audio/tools/audio_belief_live.py --device 14 --sound
```

Say Polo normally, then pause for a second. The viewer now calls Ahmad's
`tools/keyword_spotter.py` directly: the same onset gating, amplitude normalization,
Marco/Polo/unknown vocabulary and Vosk model used by the ROS audio node. It checks
processed channels 1 and 0;
Ahmad's robust GCC-PHAT estimates bearing on raw channels 2–5 during the recognised
word's sample timestamps. Speech uses 40 ms windows, rather than the clap-onset window.
Only final Polo results with usable directions update the map. Duplicate channel results
are suppressed. `[unk]` means an unrecognised word and does not update the belief.
Recognition runs in a worker independently of plotting; the model is loaded before capture.
A detected audio gap resets recognition so incomplete words cannot use mismatched audio.

Defaults are permissive: `--speech-threshold 0.35 --bearing-threshold 0.15`.
The update weight is speech confidence times direction confidence. These are heuristic
scores, not calibrated probabilities. The likelihood is `L = (1-q) + q*G`, where G is
now the **normalized angular Gaussian divided by uniform angular density**. Previously
G had peak one, letting the broad background dominate even a clear single Polo.
This correction makes one accepted event informative without changing Vosk's score,
narrowing measured uncertainty, or counting the same word repeatedly. Each update
multiplies the previous belief by L and normalises it. The default shared audio likelihood
also respects observation confidence when no explicit reliability is supplied. The colour scale shows
belief relative to a uniform prior; the dashed line is the latest bearing. Press **R** to reset.
A restricted `marco`/`polo`/`[unk]` vocabulary can still misrecognise other words; lower thresholds
increase false positives. Real voices and room acoustics need live validation.

Without a live pose CSV, keep the board stationary. 0° points out of the USB edge; +90° is anticlockwise viewed
from above. Use `--mic-yaw-deg` for board orientation, `--mic-xy X Y` for map position,
and `--bearing-offset-deg` only for measured calibration bias. This viewer measures
bearing, not distance. Optional live microphone pose support is described below.

Checks: `python marco_audio/tools/test_polo_detection.py`. The optional `--speech-wav PATH`
uses a mono int16 WAV saying "Polo. Polo. Hello there. Marco. Polo." to test the actual
recognizer and viewer with simulated +90° microphone delays and deliberately slow plotting.

#### Marco call and one Polo reply (Windows)

```powershell
python marco_audio/tools/audio_belief_live.py --device 15 --rounds --debug-speech
```

Use your current ReSpeaker WASAPI input index from `check_device.py`; it can change
after reconnecting. Connect a speaker to the ReSpeaker output. The viewer selects its
output on the same host API; use `--output-device INDEX` for another speaker output.
This Windows path uses sounddevice for playback, so ROS and Linux `aplay` are not required.
Do not run a second audio capture/speaker node alongside this viewer.

After quiet calibration, the viewer plays the included synthesized spoken
`clips/marco_spoken.wav`. Recognition is muted during playback and for 0.3 seconds
afterwards. It then listens for up to `--reply-seconds 10`, accepting just one Polo
with a usable bearing. Late recognition may finish after the deadline, but the word
itself must have occurred inside the listening window. A timeout leaves the belief alone.
Press **M** in the plot for another Marco round, preserving the previous belief;
**R** cancels the round and clears the belief. Without `--rounds`, listening is continuous.
Use `--marco-clip PATH.wav` for your own spoken clip; the old placeholder beep is not used.

The fixed grid, colour scale, confidence labels and Bayesian prior update are unchanged.
This connects the Windows audio viewer; it does not start the RGB-D camera or ROS nodes.
Keep the board stationary unless supplying capture-time poses. The 0.3-second echo guard
and recognition thresholds still need validation with your actual speaker and room.

Checks: `python marco_audio/tools/test_response_window.py` covers echo gating, timeout,
cancellation and one reply per round. The optional speech-WAV pipeline test above also
exercises rounds with mocked playback and repeated replies; it does not test physical speakers.

#### Combined live audio and RGB-D on Windows

Connect the ReSpeaker and RealSense to the laptop and keep both fixed. Install the
camera dependencies with `python -m pip install -r rgbd/requirements.txt`.
Supply a 4×4 camera optical-to-map transform in a NumPy file. For a **level**
camera facing along the microphone USB edge with microphone yaw at its default
of zero, map +X is forward, +Y is left and +Z is up. This command creates an
example transform with the camera at map position (4.10, 3.00, 0.80) metres.
Replace those three values with your measured camera position. The default
microphone XY is the map centre (4, 3). Use a measured rotation matrix if the
camera is tilted or points in a different direction.

```powershell
python -c "import numpy as np; np.save('camera_to_map.npy', [[0,0,1,4.10],[-1,0,0,3.00],[0,-1,0,0.80],[0,0,0,1]])"
python marco_audio/tools/audio_belief_live.py --device 15 --rounds --rgbd-camera-to-map camera_to_map.npy --save-map combined_belief.png
```

Use the input index reported by `check_device.py`. The first camera run may
need to download the detector weights, or you can pass `--rgbd-model PATH`.
Test with one person in view. The magenta circle marks the latest accepted depth
position and the dashed line marks the latest Polo bearing. Both update the same
grid. Press **M** to call again, **R** to reset both inputs, and close the plot to
save the final map. No video recording is required.

Camera updates require one valid 3D detection, at least one second between
updates, and at least 0.35 m change from the previous accepted position. This
limits repeated evidence from a stationary person. The camera confidence cap
and extra 0.20 m horizontal uncertainty are conservative starting settings for
the bench test. A single visible person is assumed to be the target.

#### Single-Polo simulation and RGB-D fusion checks

```powershell
python marco_audio/tools/simulate_sparse_polo.py
# Optional real Vosk test with a mono int16 WAV containing exactly one spoken Polo:
python marco_audio/tools/simulate_sparse_polo.py --speech-wav PATH_TO_ONE_POLO.wav
python marco_audio/tools/test_polo_detection.py --speech-wav PATH_TO_ONE_POLO.wav --expected-polos 1
```

The simulator saves `sim/out/sparse_polo.png` and a JSON summary. It compares the old
and new single-event weighting, retains the map through three minutes without further
observations, then applies a simulated RGB-D position. With a speech WAV, Vosk processes
one utterance followed by 180 seconds of silence and must emit exactly one usable event.
Microphone delays and RGB-D positions are synthetic; this does not establish room accuracy.

The live plot now reports model belief mass inside the ±2-sigma bearing sector, separate
from speech/direction scores. This is integrated over distance, not a probability that
Vosk recognized the word correctly. The grid, fixed colour scale, and persistence are unchanged.

For later fusion, both sensors use the same map-frame grid and `BeliefMapFilter`. After
one audio update, pass only the new visual likelihood to `update(visual=...)`; do not
reapply the stored audio likelihood every camera frame. The nonzero audio background
allows a reliable visual position to correct a mistaken audio bearing. These tests verify
the numerical combination, not a live RGB-D connection or same-person association.
Retaining the belief assumes one child stays near the inferred position between calls.
A future robot integration must exclude its own Marco playback from listening.

#### Belief reliability and moving microphones

The viewer retains its belief unchanged during silence, even for several minutes.
Only a new accepted detection or pressing R changes it. This assumes the child stays
near the last inferred location between calls. Update weight is capped at 0.8.
A single compact group must contain at least 80% of accepted directional
weight within 20° of a candidate; otherwise the bearing is rejected instead of averaging
separated directions into a false centre. Reflections can still produce a consistent wrong
bearing. One target is assumed; no speaker identity association is implemented.

The fixed colour scale shows **belief divided by uniform prior**, with values above 20
saturating. It does not rescale to make every observation look strong. The plot shows 'distance unknown' and approximate ±2-sigma boundaries (not calibrated
coverage). The latest bearing overlay persists with the belief until another detection or R. Scores are labelled
as scores, not accuracy probabilities. Real labelled room recordings are still required
for confidence calibration and false-trigger assessment.

Audio buffering is capped at one second. Older queued blocks reset recognition; final
observations arriving more than 3 seconds after capture are discarded (`--max-age`).
This rejects delayed processing; it does not expire evidence already in the map. ADC capture timestamps are mapped to Unix
time, and observations from before an R reset cannot repopulate the cleared map.
`--processed-delay-ms` compensates measured speech-channel lag relative to raw microphones:
positive values select earlier raw samples. Default 0 remains unverified on your hardware.

For a moving microphone, provide `--pose-csv PATH`. An external pose publisher must
atomically replace this CSV with a rolling history covering at least the last 10 seconds:

```text
stamp_ms,x_m,y_m,yaw_rad
```

Timestamps must be Unix epoch milliseconds on the same synchronized computer clock;
positions and yaw must describe the **microphone** in the map frame, including mounting
extrinsics. The viewer interpolates at the detected word midpoint, with at most a 250 ms
pose gap, and skips events with missing/stale poses. Do not also pass static mic pose flags.
No ROS/odometry producer is launched automatically. Words with more than 10 cm translation or 10 degrees rotation between their start and
end poses are rejected; this is a conservative guard, not within-word motion compensation.
Keep motion slow or stop to listen. Without this option the board must remain
stationary. Changing `--mic-yaw-deg` once is not live motion compensation.

`live_doa.py` listens to the board all the time. For every clap or shout it prints the
direction from each method (GCC-PHAT, GCC-PHAT robust, SRP-PHAT, plain cross-correlation)
next to the chip's two estimates, with each method's confidence. It calls the same functions
as the offline scripts and saves the whole run, so the run can be replayed later without the
board and give identical answers.

```powershell
python check_device.py                    # note the device number: it can change
python live_doa.py --device <index> --guide --distance 1.0 --min-db -60 --note "room, setup"
python live_doa.py --replay ..\recordings\<run folder>                # same answers, no board
python live_doa.py --replay ..\recordings\<run folder> --post-ms 30   # try another window
python export_clips.py ..\recordings\<run folder>                     # small clips.npz to share
```

Guided mode (`--guide`) walks through the 8 angles of section 6: turn the board, press Enter,
wait for "Clap now", clap 3 times. Type `r` to redo an angle, `x` to stop labelling and `q`
to save and quit. `--min-db -60` ignores anything quieter than −60 dBFS, which suits claps at
1 m; leave it out for quieter or more distant sounds.

Each run is saved in `recordings\live_<date>_<time>\`: `audio.npy` (the whole run, about
23 MB a minute, kept out of git by the root `.gitignore`), `events.csv` (one row per sound),
`summary.txt`, `labels.csv`, `chip.csv` and `session.json`.

**Why the window ends 2 ms after the onset (5 Nov 2026).** In the live test
`recordings/live_20261105_2114` (24 claps, 8 directions, 1 m) the board stood about 30 cm in
front of a wall, on the far side from the clapper. The wall's echo arrived about
0.6 m ÷ 343 m/s ≈ 1.75 ms after the direct sound. With the old window (5 ms before to 30 ms
after the onset), GCC-PHAT was more than 10° off on 9 of 24 claps, the worst by 110°. With the
window ending 2 ms after the onset: median 1.0°, worst 4.4°, none over 10°. Across all three
clap sessions (72 claps), windows ending 1.5 to 2 ms after the onset did about equally well,
and 2.5 ms or more got worse next to the wall. On the 24 and 28 Oct sessions the change moved
the GCC-PHAT median by only 0.2°. The run's folder keeps every clap (`clips.npz`) and both
replays (`summary_replay.txt` with the old window, `summary_replay_5-2ms.txt` with the new
one); its full `audio.npy` is too big for GitHub.

## 9. Room simulation (`sim/`)

Simulated rooms show how each method copes with echoes before testing in real rooms.
`pyroomacoustics` [3] models each wall reflection as a mirror-image copy of the source [4].

```powershell
pip install -r requirements-sim.txt   # pyroomacoustics, only needed for sim/
python sim\benchmark.py --quick       # about a minute; drop --quick for the full run
python sim\plot_benchmark.py          # -> sim\out\sim_error_vs_rt60.png
```

Result (28 Oct 2026, 768 simulated events per method): plain cross-correlation reached 50°
error on ringing claps in echoey rooms; GCC-PHAT and SRP-PHAT never exceeded 5.1°. On
click-like sounds all methods are within a few degrees. The simulation leaves out mic
mismatch, the board's case and table reflections, so real recordings decide.

## 10. ROS 2 nodes (`audio_node`, `speech_node`)

To run the audio input to the fusion belief map, start `audio_node` and the robot's TF publishers, source the ROS workspace, then run this from the repository root:

```bash
python3 -m sensor_fusion.marco_audio_bridge
ros2 topic echo /marco/fusion/audio_belief --once
```

The bridge uses the transform from the sound's frame (normally `mic_array_link`) to `map` at the sound onset. Mount the microphone level. The output is a JSON probability grid in a ROS `std_msgs/String`, with rows along map Y and columns along map X. This standalone node maintains an audio belief. A combined caller can reuse `sound_observation()` and `audio_likelihood()` with the microphone's map position and yaw, then pass that likelihood to the same filter update as its visual likelihood.

The current audio node emits unclassified sounds, so the bridge accepts directions with confidence at least 0.5 by default. Other sound sources can affect the belief. Use `--ros-args -p accept_unclassified:=false` to require a `polo` keyword once the publisher supplies it. Use `--ros-args -p map_frame:=YOUR_FRAME` if the fusion grid is defined in a different fixed frame.

ROS 2 is the software the robot's parts use to talk to each other. A **node** is one running
program, a **topic** is a named channel, and a **message** is one item sent on a topic with fixed
fields. This folder is a ROS 2 Humble package with two nodes:

- **`audio_node`** (Marco's ears) listens to the board and publishes one `SoundEvent` message per
  sound on `/marco/audio/sound_event`: the direction (`azimuth`, radians), its uncertainty, a
  confidence from 0 to 1 and the loudness. It imports the `Listener` class from
  `tools/live_doa.py`, so a sound gets the same answer here as in the live clap test (section 8).
  With `source:=replay` it plays a saved run through the same code instead of the microphone.
- **Keyword spotting.** If the Vosk speech recogniser and its model are installed (run sheet,
  section 10), `audio_node` also works out whether the sound was the word "marco" or "polo"
  and puts it in the message's `keyword` field (`type` becomes `keyword`). It hands
  `tools/keyword_spotter.py` the sound from 0.3 s before to 1.0 s after the start of each sound,
  taken from the channel the board's chip cleans up for speech. The recogniser may only answer
  "marco", "polo" or "something else", and a word counts only if its confidence is at least
  0.6 and it starts when the sound starts. Because the whole word has to be heard first, each
  message then goes out about a second after its sound started (the time stamp is still the
  start of the sound). Without Vosk the node works as before and `keyword` stays empty;
  `-p keywords:=false` switches it off. First test on a real voice, 17 Nov 2026 (one speaker,
  1 m from the board, quiet room, on a laptop): 24 of 24 spoken "Polo!"s were caught, each with
  confidence 1.00. A minute of ordinary talk at normal volume stayed under the sound detector's
  loudness limit, so none of it reached the recogniser. With that limit lowered by 10 dB, 2 of
  23 pieces of the same talk were mistaken for "polo" (about 2 a minute), both with confidence
  below 0.8. Runs: `recordings/live_20261117_2213` (the words) and `live_20261117_2222` (the
  talk). Not measured yet: other voices, a noisy room, and the Jetson.
- **Voice window for the game words (24 Nov 2026).** A word gets its direction measured twice.
  The first look, like every sound's, uses 5 ms before to 2 ms after the start of the sound:
  that suits a sharp clap, but the "P" of "Polo" starts softly, so its six mic-pair delays come
  out blurred. Once the word is recognised, `audio_node` measures its direction again from 5 ms
  before to 30 ms after its start (`voice_post_ms`, default 30; `0` = off) and takes its
  confidence from that direction's own error bar (`tools/doa_phat.py`, `voice_confidence`):
  1 at ±5° or tighter, 0.5 at ±10°, 0 at ±15° or wider, times the check that the delays are
  physically possible. Claps and other sounds keep the first look. The sound is still in memory
  when the word is recognised (the listener keeps the last 6 s), so nothing waits longer. On the
  17 Nov "Polo!" run (24 words, 1 m; `tools/voice_rescore.py`):

  | Set-up (robust GCC-PHAT) | more than 10° off | confidence ≥ 0.5 | of those, right | of those, wrong | worst |
  |---|---|---|---|---|---|
  | first look, clap score (before 24 Nov) | 7 | 5 | 2 | 3 | 34.1° |
  | voice window, voice score | 3 | 21 | 19 | 2 | 15.8° |

  19 of the 24 words were within their own error bar and 22 within twice it. The two wrong words
  that pass are both from the 90° spot, where all three takes read 9–16° low. Both settings were
  chosen on this same run, so they still have to be checked on a new recording.
- **`speech_node`** (Marco's voice) plays `clips/<name>.wav` through the board when a name arrives
  on `/marco/speech/say`, and publishes `true` on `/marco/speech/active` while it plays.
  `audio_node` ignores sounds that start while that is true, so Marco does not report his own
  voice. The four clips (`marco`, `polo`, `found_you`, `sleepy`) are spoken by a computer voice.
  They were made on 17 Nov 2026 with the Piper text-to-speech program and its
  `en_US-bryce-medium` voice (see Sources). To remake one: `pip install piper-tts`, then
  `python -m piper.download_voices en_US-bryce-medium`, then
  `python -m piper -m en_US-bryce-medium -f clips/marco.wav -- "Marco!"`.
  The game's countdown and face-check clips (`countdown`, `show_face`, `look_at_me`) come from
  `tools/make_game_clips.py --model en_US-bryce-medium.onnx`, same voice.
  `tools/make_placeholder_clips.py` writes beeps over them, so run it only to get the beeps back.
- The message type is a package of its own, `../marco_audio_msgs` (`msg/SoundEvent.msg`).

Build it on Ubuntu 22.04 with ROS 2 Humble (the robot's Jetson, or WSL2 on a Windows laptop):

```bash
sudo apt-get install -y --no-upgrade python3-numpy python3-scipy python3-matplotlib
mkdir -p ~/marco_ws/src && cd ~/marco_ws/src
git clone https://github.com/luqeei1/jaffa.git
cd ~/marco_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash          # again in every new terminal
```

`--symlink-install` makes the build point at these source files instead of copying them, so an
edit takes effect without rebuilding and `audio_node` can find a run in `recordings/` by its name.

Run them, each in its own terminal:

```bash
ros2 run marco_audio audio_node --ros-args -p source:=replay -p replay_path:=dirtest_20261028_1921
ros2 topic echo /marco/audio/sound_event            # every message as it is published
ros2 run marco_audio speech_node
ros2 topic pub --once /marco/speech/say std_msgs/msg/String "{data: marco}"
```

The replay prints one line per clap. The first three are always −3.8°, −3.9° and −2.1°.
Leave out everything after `audio_node` to use the live microphone. That also needs PortAudio
and the `sounddevice` library (run sheet, section 10), and it needs Linux to see the board: the
Jetson does, WSL does not, so on a laptop use replay. Each node lists its parameters at the top
of its file.

Checks that need no ROS 2 and no board (stand-in ROS modules in `test/`), from this folder:

```bash
python test/test_audio_node.py     # 28 checks: replay publishes exactly what live_doa.py finds
python test/test_speech_node.py    # 23 checks: queueing, the speaking flag, a player that fails
python test/test_launch_file.py    # 48 checks: what the launch file starts, and with what settings
python test/test_keyword_spotter.py  # 44 checks: which words count, how audio_node uses the spotter,
                                     #   and the second look at a word (voice window)
```

With Vosk and its model installed, `test_keyword_spotter.py` runs 4 more checks with the real
recogniser: silence and hiss are not words, and none of the 24 claps of the 28 Oct session is
called "marco" or "polo". To see what the spotter says for every sound of a saved run:

```bash
cd tools
python keyword_spotter.py ../recordings/dirtest_20261028_1921
```

To see what the voice window does to the words of a saved run (it reads the run's `audio.npy`,
or its `clips.npz` if that is all there is, and writes `voice_rescore_5-30ms.txt` and `.csv`):

```bash
cd tools
python voice_rescore.py ../recordings/live_20261117_2213
```

## 11. Launch file

`launch/marco_audio.launch.py` starts both nodes with one command. It also publishes where the
board sits on the robot, as a static transform `base_link -> mic_array_link`: without it the
angle in a `SoundEvent` has nothing to be measured from.

```bash
ros2 launch marco_audio marco_audio.launch.py                    # the live board
ros2 launch marco_audio marco_audio.launch.py source:=replay     # saved clap test in a loop, no board
ros2 launch marco_audio marco_audio.launch.py mic_x:=0.30 mic_y:=0.0 mic_z:=0.29 mic_yaw_deg:=0
ros2 launch marco_audio marco_audio.launch.py keywords:=false    # directions only, no word spotting
ros2 launch marco_audio marco_audio.launch.py --show-args        # every setting and its default
```

`mic_x`, `mic_y` and `mic_z` are the board's position in metres from `base_link` (forward, left,
up). `mic_yaw_deg` is the way its USB edge points (0 = the robot's front, 90 = its left). Give
the board's rotation in one place only: `mic_yaw_deg` (in the transform) or `yaw_offset_deg`
(added inside `audio_node`). The launch file refuses both at once, because the rotation would be
counted twice.

## 12. On the robot's Jetson

[`docs/JETSON_RUNSHEET.md`](docs/JETSON_RUNSHEET.md) is the step-by-step sheet: connecting, which
terminal window each command goes in, what to expect, a fallback, troubleshooting, the first-time
set-up, and the interface (topics and message fields) for the other nodes.

Result (11 Nov 2026, the team's Jetson Orin Nano, Ubuntu 22.04, ROS 2 Humble): Linux offers the
board as one sound card with 6 inputs and 2 outputs. The replay gave the same 24 answers as on
the laptop. Live, finger clicks from in front of the USB edge were reported at +1.5° to +2.0°,
and from the opposite side at −173.6° to −174.5°, all with confidence 1.00. `speech_node` played
its clips through the board's 3.5 mm jack.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Only 2 channels after flashing | Device Manager → uninstall every reSpeaker entry → unplug/replug so Windows reloads the driver |
| Raw channels (ch2–ch5) silent | Same as above (known Windows issue with the 6-ch firmware) |
| No sound device after Zadig | Zadig replaced the audio driver: uninstall in Device Manager, replug |
| `CLIPPED` in record.py | Clap further away, or more softly |
| `Invalid number of channels` when a script opens the board | The device number changed: run `check_device.py` and use the WASAPI line marked OK |
| Many low-confidence answers near a wall, some pointing backwards | A strong echo inside the window: keep the window ending 2 ms after the onset (default in `live_doa.py`; `--post-ms 2` for `analyse_phat_session.py`), or move the board away from the wall |
| Angle wrong but `|u|` ≈ 1 | Mic order/orientation wrong: do the tap test |
| `|u|` far from 1, delays marked "impossible" | Bad recording (echo, clipping, wrong channels) |
| Anything while running the ROS 2 nodes or on the Jetson | See the table in section 8 of `docs/JETSON_RUNSHEET.md` |

## Sources

[1] C. H. Knapp and G. C. Carter, "The generalized correlation method for estimation of
time delay," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 24, no. 4, pp. 320–327, 1976.
[2] J. H. DiBiase, H. F. Silverman and M. S. Brandstein, "Robust localization in reverberant
rooms," in *Microphone Arrays*, M. Brandstein and D. Ward, Eds. Springer, 2001, pp. 157–180.
[3] R. Scheibler, E. Bezzam and I. Dokmanić, "Pyroomacoustics: A Python package for audio room
simulation and array processing algorithms," in *Proc. IEEE ICASSP*, 2018, pp. 351–355.
[4] J. B. Allen and D. A. Berkley, "Image method for efficiently simulating small-room
acoustics," *J. Acoust. Soc. Am.*, vol. 65, no. 4, pp. 943–950, 1979.
Full list with DOIs: `docs/references.bib`.

### Hardware and firmware sources

- Seeed Studio wiki, *Getting Started with ReSpeaker XVF3800*:
  <https://wiki.seeedstudio.com/respeaker_xvf3800_introduction/> (firmware files,
  flashing, Safe Mode, mic geometry, Windows troubleshooting)
- Seeed, `python_control/xvf_host.py` in
  <https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY> (USB control
  protocol and command ids used by `chip_doa.py`); `xmos_firmwares/usb/readme.md`
  (firmware changelog and 6-channel layout)

### Software used for Marco's voice

- Piper text-to-speech (Open Home Foundation), <https://github.com/OHF-Voice/piper1-gpl>, with
  the voice `en_US-bryce-medium` from <https://huggingface.co/rhasspy/piper-voices>. The voice's
  model card gives its licence as public domain. Used on 17 Nov 2026 to make the four clips
  in `clips/`.
