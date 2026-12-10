#!/usr/bin/env python3
"""
audio_node - Marco's ears as a ROS 2 node (Ahmad, Nov 2026).

What it does
    Listens to the ReSpeaker board (or plays back a saved run). Each time a clap or a shout
    starts, it publishes ONE SoundEvent message: where the sound came from, how sure it is and
    how loud it was. Other nodes (the belief map) subscribe to that topic.

    If the Vosk speech recogniser and its model are installed, it also works out WHAT the sound
    was: the word "marco", the word "polo", or neither (tools/keyword_spotter.py). The answer
    goes in the message's "keyword" box, and "type" becomes "keyword". The recogniser has to
    hear the whole word first, so each message then goes out about a second after its sound
    started. The time stamp inside the message is still the moment the sound started.

    A game word gets its direction measured a second time. The first look uses only the first
    2 ms of a sound, which suits a sharp clap; the soft "P" of "Polo" needs longer. So once the
    word is recognised, its direction is measured again from 5 ms before to 30 ms after its
    start (voice_post_ms), and its confidence comes from that direction's own error bar
    (tools/doa_phat.py, voice_confidence). Claps and all other sounds keep the first look.

    The listening and the direction finding are NOT re-written here. This file imports the
    Listener class from tools/live_doa.py - the code the live clap test used - so a sound gets
    the same answer here as it did there.

Run it (after "colcon build" and "source install/setup.bash")
    ros2 run marco_audio audio_node
        live: finds the board by its name and listens

    ros2 run marco_audio audio_node --ros-args -p source:=replay -p replay_path:=<run folder>
        replay: plays a saved run from recordings/ through the same code, no board needed

    ros2 topic echo /marco/audio/sound_event
        in a second terminal: shows every message as it is published

Parameters (add them after --ros-args as  -p name:=value)
    source               live (default) or replay
    device               live: part of the sound device's name, or its index number.
                         Empty (default) = look for "respeaker" / "xvf" / "3800" in the name
    replay_path          replay: folder of a saved run (a live_... or dirtest_... folder).
                         Just the folder's name is enough if it is in this package's
                         recordings/ and the build used --symlink-install
    replay_rate          replay: 1 = real time (default), 5 = five times faster
    replay_loop          replay: true = start again when the run ends (default false)
    method               which direction finder fills the message:
                         gcc_phat_robust (default), gcc_phat or srp_phat
    frame_id             frame the angle is measured in (default mic_array_link)
    yaw_offset_deg       added to every angle. 0 (default) when the board's USB edge faces
                         Marco's front; 90 if the USB edge faces Marco's left; and so on
    trigger_db           how many dB above the room's background starts a sound
                         (0 = automatic: live_doa.py's value, or the saved run's own)
    min_db               sounds quieter than this (dBFS) are ignored (0 = automatic, as above)
    min_confidence       sounds whose direction scores below this are not published (default 0).
                         With keyword spotting on, a "marco" or "polo" is published even then
    mute_while_speaking  true (default) = ignore sounds that start while Marco is speaking
    mute_hold_s          ...and for this long after he stops (default 0.3 s)
    topic                where the SoundEvents go (default /marco/audio/sound_event)
    speaking_topic       where speech_node says it is speaking (default /marco/speech/active)
    keywords             auto (default) = spot "marco" / "polo" if Vosk and its model are
                         installed, otherwise carry on without. true = insist (stop with an
                         error if they are missing). false = off
    kws_model            the Vosk model folder. Empty (default) = look in the usual places,
                         first of all ~/marco_ws/models/vosk-model-small-en-us-0.15
    kws_channel          which sound the recogniser listens to: 1 (default) = the channel the
                         board's chip cleans up for speech, 0 = its other cleaned-up channel,
                         raw = the average of the four raw microphones
    kws_min_conf         a word the recogniser is less sure of than this is ignored (default 0.6)
    kws_post_s           how much sound after the start of a sound the recogniser gets
                         (default 1.0 s). Longer = later messages
    voice_post_ms        for a "marco" or "polo": how far after the start of the word its
                         direction is measured the second time, in ms (default 30; it starts
                         5 ms before). 0 = off: game words keep the first look, like claps
"""
import math
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np

# The analysis scripts import matplotlib for their figures. "Agg" means "draw to files only",
# so nothing here ever tries to open a window (the robot has no screen).
os.environ.setdefault("MPLBACKEND", "Agg")

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool

from marco_audio_msgs.msg import SoundEvent


def _find_tools():
    """Find the folder with live_doa.py and the other direction-finding scripts, and add it to
    Python's search path so they can be imported. After a build they sit in this package's
    'share' folder; when run straight from the source tree they are in ../tools."""
    places = []
    try:
        from ament_index_python.packages import get_package_share_directory
        places.append(Path(get_package_share_directory("marco_audio")) / "tools")
    except Exception:                                    # not built yet, or run without ROS
        pass
    places.append(Path(__file__).resolve().parent.parent / "tools")
    for folder in places:
        if (folder / "live_doa.py").exists():
            sys.path.insert(0, str(folder))
            # The other place is searched after this one. A script added to the source folder
            # since the last "colcon build" is then still found (with --symlink-install).
            sys.path.extend(str(p) for p in places if p != folder and p.is_dir())
            return folder
    raise ImportError("Cannot find live_doa.py. Looked in: " + ", ".join(map(str, places)))


TOOLS_DIR = _find_tools()
import live_doa as ld      # noqa: E402  (must come after _find_tools)
import mic_array as ma     # noqa: E402
import keyword_spotter as ks   # noqa: E402  (loads the recogniser only when it is switched on)
import doa_phat as dp      # noqa: E402

FS = ma.FS
BLOCK = 320                                   # 20 ms of audio, the block size live_doa.py uses
NAME_HINTS = ("respeaker", "xvf", "3800")     # words to look for in the board's device name
# SoundEvent.method -> the name live_doa.py gives that method's results
METHODS = {"gcc_phat": "gcc", "gcc_phat_robust": "robust", "srp_phat": "srp"}
KWS_RING_S = 8.0                              # seconds of sound kept for the keyword spotter


def wrap_pi(angle):
    """Bring an angle in radians into the range -pi..pi (so 350 deg becomes -10 deg)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def find_device(sd, wanted):
    """Index of the sound device to record from. `wanted` is an index number, part of a name,
    or empty (= look for the ReSpeaker). Raises an error that lists the devices if none fits."""
    wanted = str(wanted).strip()
    if wanted.lstrip("-").isdigit():
        return int(wanted)
    hints = (wanted.lower(),) if wanted else NAME_HINTS
    devices = list(sd.query_devices())
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] >= ma.N_CHANNELS and any(h in dev["name"].lower() for h in hints):
            return i
    listing = "\n".join(f"  {i}: {d['name']} ({d['max_input_channels']} inputs)"
                        for i, d in enumerate(devices) if d["max_input_channels"] > 0)
    raise RuntimeError(
        f"No sound device with {ma.N_CHANNELS} or more inputs matches {hints}. Is the board "
        f"plugged in? Input devices found:\n{listing or '  (none)'}\n"
        f"Pick one with  -p device:=<index or part of the name>")


class AudioNode(Node):
    def __init__(self):
        super().__init__("audio_node")
        self.source = str(self._param("source", "live")).lower()
        self.method = str(self._param("method", "gcc_phat_robust"))
        self.frame_id = str(self._param("frame_id", "mic_array_link"))
        self.yaw_offset = math.radians(float(self._param("yaw_offset_deg", 0.0)))
        self.min_confidence = float(self._param("min_confidence", 0.0))
        self.mute_while_speaking = bool(self._param("mute_while_speaking", True))
        self.mute_hold_ns = int(float(self._param("mute_hold_s", 0.3)) * 1e9)
        self.replay_rate = max(float(self._param("replay_rate", 1.0)), 0.01)
        self.replay_loop = bool(self._param("replay_loop", False))
        device = self._param("device", "")
        replay_path = str(self._param("replay_path", ""))
        trigger_db = float(self._param("trigger_db", 0.0))
        min_db = float(self._param("min_db", 0.0))
        topic = str(self._param("topic", "/marco/audio/sound_event"))
        speaking_topic = str(self._param("speaking_topic", "/marco/speech/active"))
        keywords = str(self._param("keywords", "auto")).strip().lower()
        kws_model = str(self._param("kws_model", ""))
        self.kws_channel = str(self._param("kws_channel", 1)).strip().lower()
        kws_min_conf = float(self._param("kws_min_conf", ks.MIN_CONF))
        self.kws_pre = int(ks.PRE_S * FS)
        self.kws_post = int(float(self._param("kws_post_s", ks.POST_S)) * FS)
        self.voice_post_ms = float(self._param("voice_post_ms", dp.VOICE_WIN_MS[1]))
        self.voice_pre = int(round(dp.VOICE_WIN_MS[0] * FS / 1000))
        self.voice_post = int(round(self.voice_post_ms * FS / 1000))

        if self.method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}, not '{self.method}'")
        if self.source not in ("live", "replay"):
            raise ValueError(f"source must be live or replay, not '{self.source}'")
        if self.kws_channel not in ("0", "1", "raw", "-1"):
            raise ValueError(f"kws_channel must be 0, 1 or raw, not '{self.kws_channel}'")
        if not 0.3 * FS <= self.kws_post <= (KWS_RING_S - 2.0) * FS:
            raise ValueError(f"kws_post_s must be between 0.3 and {KWS_RING_S - 2.0:g} seconds")
        if not (self.voice_post_ms == 0 or 2.0 <= self.voice_post_ms <= 250.0):
            raise ValueError(f"voice_post_ms must be 0 (off) or between 2 and 250, not {self.voice_post_ms:g}")

        # A publisher sends messages on a topic; a subscription receives them.
        self.pub = self.create_publisher(SoundEvent, topic, 10)
        self.create_subscription(Bool, speaking_topic, self._on_speaking, 10)
        self.speaking = []            # [start_ns, end_ns or None] for each time Marco spoke
        self.published = self.muted = self.skipped = self.keywords_found = 0
        self.recent_words = []        # (keyword, start ns) of the last words sent, to drop repeats
        self.stream = None
        self.warm_reported = False
        # The keyword spotter is loaded before the microphone is opened: loading its model takes
        # a second or two, and no sound should pile up while that happens.
        self.spotter, self.kws_ring, self.waiting, self.spotter_failed = None, None, [], False
        self._start_keywords(keywords, kws_model, kws_min_conf)

        if self.source == "replay":
            if not replay_path:
                raise ValueError("source:=replay also needs  -p replay_path:=<run folder>")
            folder = self._find_run(replay_path)
            try:
                data, _, _, run_trigger, run_min_db, _ = ld.load_run(folder)
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"{folder.name} has no audio in it ({e.filename} is missing). Live runs keep "
                    f"their audio.npy off GitHub because of its size: use a dirtest_... folder, "
                    f"or copy the run's audio.npy into it.") from None
            self.replay_data, self.replay_pos, self.replay_owed = data, 0, 0.0
            self.trigger_db = trigger_db or run_trigger          # 0 = use the run's own setting
            self.min_db = min_db or run_min_db
            self.get_logger().info(
                f"Replaying {folder.name}: {len(data) / FS:.0f} s of audio at "
                f"{self.replay_rate:g}x speed. Publishing {self.method} on {topic}")
            self.timer = self.create_timer(BLOCK / FS, self._tick_replay)
        else:
            import sounddevice as sd                 # only needed for the real microphone
            index = find_device(sd, device)
            self.trigger_db = trigger_db or ld.TRIGGER_DB
            self.min_db = min_db or ld.MIN_DB
            self.blocks, self.overflows = queue.Queue(), 0
            self.last_audio, self.silent_warned = time.monotonic(), False

            def callback(indata, frames, time_info, status):
                """Runs in the sound driver's own thread every 20 ms: copy the block, get out."""
                if status.input_overflow:
                    self.overflows += 1
                self.blocks.put(indata.copy())

            self.stream = sd.InputStream(device=index, channels=ma.N_CHANNELS, samplerate=FS,
                                         dtype="float32", blocksize=BLOCK, callback=callback,
                                         # 250 ms driver buffer (default "low" is a few tens of ms):
                                         # a busy CPU can now be late to the callback without losing
                                         # samples (392 overflows in the 10 Dec 22:44 run). Blocks are
                                         # still 20 ms; audio may just arrive up to ~0.25 s later.
                                         latency=0.25)
            self.stream.start()
            self.get_logger().info(
                f"Listening to device {index}: {sd.query_devices(index)['name']}. "
                f"Publishing {self.method} on {topic}. Stay quiet for a moment...")
            self.timer = self.create_timer(0.01, self._tick_live)

        self.listener = self._new_listener()

    # ---- small helpers ------------------------------------------------------------------------
    def _param(self, name, default):
        """Declare a parameter and return its value. dynamic_typing lets  -p replay_rate:=5
        work as well as 5.0 (ROS 2 otherwise refuses a whole number where a decimal is expected)."""
        return self.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True)).value

    def _new_listener(self):
        # No labels (nobody is telling us the true angle) and no chip readings: the chip's own
        # direction is only used for comparison in live_doa.py's tests.
        if self.spotter is not None:
            # The spotter's own loop of tape: the last few seconds of the channel it listens to.
            # It starts together with the listener, so both count samples from the same zero.
            self.kws_ring = ld.Ring(KWS_RING_S, 1)
        return ld.Listener(ld.Labels(), None, self.trigger_db, self.min_db)

    def _start_keywords(self, mode, model, min_conf):
        """Switch the keyword spotter on, if it was asked for and can be."""
        if mode in ("false", "0", "no", "off"):
            return
        if mode not in ("auto", "true", "1", "yes", "on"):
            raise ValueError(f"keywords must be auto, true or false, not '{mode}'")
        try:
            self.spotter = ks.KeywordSpotter(model, min_conf=min_conf)
        except Exception as e:                      # not installed, no model, model will not load
            if mode != "auto":
                raise
            self.get_logger().info(f"Keyword spotting is off, so 'keyword' stays empty. Reason: {e}")
            return
        heard_on = "the four raw mics" if self.kws_channel in ("raw", "-1") else f"channel {self.kws_channel}"
        self.get_logger().info(
            f"Keyword spotting is on: listening for {', '.join(self.spotter.words)} on {heard_on} "
            f"(model {self.spotter.model_path.name}, confidence at least {min_conf:g}). "
            f"Each message now goes out about {self.kws_post / FS + 0.1:.1f} s after its sound started.")
        if self.voice_post:
            self.get_logger().info(
                f"A game word's direction is measured again from {dp.VOICE_WIN_MS[0]:g} ms before to "
                f"{self.voice_post_ms:g} ms after its start, and scored from its error bar.")

    def _find_run(self, path):
        """The run folder: as given, or by name inside the package's recordings/ folder."""
        # .resolve() follows the links that "colcon build --symlink-install" makes, back to the
        # source folder, which is where recordings/ lives.
        recordings = (TOOLS_DIR / "live_doa.py").resolve().parent.parent / "recordings"
        for folder in (Path(path).expanduser(), recordings / path):
            if (folder / "session.json").exists():
                return folder
        raise FileNotFoundError(f"No saved run at '{path}' (a run folder has a session.json in it)")

    def _now_ns(self):
        return self.get_clock().now().nanoseconds

    # ---- Marco's own voice --------------------------------------------------------------------
    def _on_speaking(self, msg):
        """speech_node sends true when Marco starts speaking and false when he stops."""
        now = self._now_ns()
        if msg.data and not (self.speaking and self.speaking[-1][1] is None):
            self.speaking.append([now, None])
            del self.speaking[:-50]                                   # keep the last 50 only
        elif not msg.data and self.speaking and self.speaking[-1][1] is None:
            self.speaking[-1][1] = now

    def _was_speaking(self, stamp_ns):
        """True if a sound that started at stamp_ns began while Marco was speaking (or just after)."""
        return self._mute_end(stamp_ns) is not None

    def _mute_end(self, stamp_ns):
        """When the muting that covers stamp_ns ends (ns; inf while Marco is still speaking), or None
        if stamp_ns is not muted."""
        for start, end in self.speaking:
            if start - 50_000_000 <= stamp_ns and (end is None or stamp_ns <= end + self.mute_hold_ns):
                return math.inf if end is None else end + self.mute_hold_ns
        return None

    # ---- audio in -----------------------------------------------------------------------------
    def _tick_live(self):
        """Called 100 times a second: take every block the sound card has delivered so far."""
        got_audio = False
        while True:
            try:
                block = self.blocks.get_nowait()
            except queue.Empty:
                break
            got_audio = True
            self._feed(block, 1.0)
        now = time.monotonic()
        if got_audio:
            self.last_audio, self.silent_warned = now, False
        elif now - self.last_audio > 2.0 and not self.silent_warned:
            self.silent_warned = True
            self.get_logger().warning("No audio has arrived from the board for 2 s. Is it still plugged in?")

    def _tick_replay(self):
        """Called every 20 ms: feed the next block(s) of the saved run, as if they were live."""
        self.replay_owed += self.replay_rate
        while self.replay_owed >= 1.0:
            self.replay_owed -= 1.0
            if self.replay_pos >= len(self.replay_data):
                self._release(everything=True)      # sounds still waiting for the spotter
                if self.replay_loop:
                    self.get_logger().info("Replay finished - starting again.")
                    self.replay_pos, self.warm_reported = 0, False
                    self.listener = self._new_listener()
                else:
                    self.get_logger().info(
                        f"Replay finished: {self.published} sounds published, {self.muted} muted, "
                        f"{self.skipped} skipped. Press Ctrl+C to stop.")
                    self.timer.cancel()
                    return
            block = self.replay_data[self.replay_pos:self.replay_pos + BLOCK]
            self.replay_pos += BLOCK
            self._feed(block, self.replay_rate)

    def _feed(self, block, rate):
        """Give one block of audio to the listener and publish any sound it has finished with."""
        if self.spotter is not None:
            self.kws_ring.write(ks.pick_channel(block, self.kws_channel).reshape(-1, 1))
        events = self.listener.feed(block)
        if self.listener.warmed_up and not self.warm_reported:
            self.warm_reported = True
            floor = self.listener.detector.floor
            self.get_logger().info(
                f"Background {floor:.0f} dBFS, so a sound must pass "
                f"{max(floor + self.trigger_db, self.min_db):.0f} dBFS. Listening.")
        for ev in events:
            # The sound started (total - sample) samples ago; turn that into a time stamp.
            lag_s = (self.listener.total - ev["sample"]) / (FS * rate)
            self._publish(ev, self._now_ns() - int(lag_s * 1e9))
        self._release()

    # ---- one sound -> one message -------------------------------------------------------------
    def _publish(self, ev, stamp_ns):
        key = METHODS[self.method]
        az_deg, conf, std_deg = ev[key], ev[key + "_conf"], ev[key + "_std"]
        if any(math.isnan(v) for v in (az_deg, conf, std_deg)):
            self.skipped += 1                       # too close to the edge of the buffer to analyse
            return
        doubtful = conf < self.min_confidence
        if doubtful and self.spotter is None:
            self.skipped += 1
            return
        if self.mute_while_speaking and self._was_speaking(stamp_ns):
            if self.spotter is None or self.spotter_failed:
                self._mute(ev)
                return
            # The sound started while Marco spoke, but it may run on into an answer: the detector
            # keeps a sound open until 0.35 s of quiet, so Marco's tail + a quick "Polo!" is one
            # sound. Let the spotter hear it; only a word that starts after the muting is kept.
            ev["muted"] = True
            self.waiting.append((ev, stamp_ns, doubtful))
            return
        if self.spotter is None:
            self._send(ev, stamp_ns)                # no keyword spotter: send it straight away
        else:
            # The spotter needs to hear the whole word first. A sound with a doubtful direction
            # waits too: if it turns out to be "marco" or "polo" it is still worth sending.
            self.waiting.append((ev, stamp_ns, doubtful))

    def _release(self, everything=False):
        """Send the waiting sounds whose stretch of audio for the keyword spotter has arrived.
        everything=True sends all of them now, with whatever audio there is (end of a replay)."""
        while self.waiting:
            ev, stamp_ns, doubtful = self.waiting[0]
            onset, ring = int(ev["sample"]), self.kws_ring
            if not everything and ring.n < onset + self.kws_post:
                return                              # its second of sound is not complete yet
            self.waiting.pop(0)
            a = max(onset - self.kws_pre, ring.n - len(ring.buf), 0)
            b = min(onset + self.kws_post, ring.n)
            if b > a and not self.spotter_failed:
                try:
                    answer = self.spotter.spot(ring.read(a, b).ravel(), (onset - a) / FS)
                    ev["keyword"], ev["keyword_conf"] = answer["keyword"], answer["conf"]
                    ev["keyword_offset"] = float(answer.get("offset", 0.0))
                    ev["heard"] = answer["found"]
                except Exception as e:              # never let the recogniser stop the directions
                    self.spotter_failed = True
                    self.get_logger().error(f"The keyword spotter failed and is now off: {e}")
            # A word that starts well after the sound did (LATE_S < offset <= LATE_MAX_S): the
            # message is stamped, and the direction measured, at the word itself.
            offset = ev.get("keyword_offset", 0.0) if ev.get("keyword") else 0.0
            late = offset > ks.LATE_S
            word_ns = stamp_ns + int(max(offset, 0.0) * 1e9)
            if ev.get("muted"):
                mute_end = self._mute_end(stamp_ns)
                if not ev.get("keyword") or mute_end is None or word_ns <= mute_end:
                    self._mute(ev)                  # Marco's own voice (or a word said over it)
                    continue
                late = True                         # the word came after Marco: measure it there
            if ev.get("keyword"):
                # The same word can come twice: inside a sound that started before it, and as its
                # own sound. Keep the first.
                if any(w == ev["keyword"] and abs(word_ns - t) < 300_000_000 for w, t in self.recent_words):
                    self.skipped += 1
                    continue
                self.recent_words = (self.recent_words + [(ev["keyword"], word_ns)])[-10:]
            if late:
                ev["sample"] = onset + int(round(max(offset, 0.0) * FS))
                ev["late_word_s"] = offset
                stamp_ns = word_ns
            if ev.get("keyword") and self.voice_post:
                self._voice_direction(ev)
            if doubtful and not ev.get("keyword"):
                self.skipped += 1                   # doubtful direction and not a game word: drop it
                continue
            self._send(ev, stamp_ns)

    def _mute(self, ev):
        self.muted += 1
        self.get_logger().info(f"Sound at {ev['t']:.2f} s ignored: Marco was speaking.")

    def _voice_direction(self, ev):
        """A game word: measure its direction again over the voice window and score it with the
        voice score (tools/doa_phat.py). The listener keeps the last 6 s of the four raw mics and a
        word is only recognised about 1 s after it starts, so its sound is normally still there.
        If it is not (end of a replay), the word keeps its first look. Returns True if measured."""
        onset, ring = int(ev["sample"]), self.listener.ring
        a, b = onset - self.voice_pre, onset + self.voice_post
        if a < max(ring.n - len(ring.buf), 0) or b > ring.n:
            self.get_logger().warning(
                f"Word at {ev['t']:.2f} s: not enough of its sound is left to measure it again, "
                f"so it keeps the direction from its first {ld.WIN_POST_MS:g} ms.")
            return False
        res = dp.localise(ring.read(a, b).astype(np.float64), mic_xy=ma.MIC_POSITIONS)
        voice_conf = dp.voice_event_fields(res)
        key = METHODS[self.method]
        ev["first_look"] = (ev[key], ev[key + "_conf"])            # shown in the log line
        for name, method in (("gcc", "gcc_phat"), ("robust", "gcc_robust"), ("srp", "srp_phat")):
            ev[name] = float(np.degrees(res[method]["azimuth_rad"]) % 360.0)
            ev[name + "_std"] = float(np.degrees(res[method]["azimuth_std_rad"]))
            ev[name + "_conf"] = voice_conf[method]
        ev["robust_label"] = res["gcc_robust"]["label"]
        return True

    def _send(self, ev, stamp_ns):
        key = METHODS[self.method]
        az_deg, conf, std_deg = ev[key], ev[key + "_conf"], ev[key + "_std"]
        keyword = str(ev.get("keyword") or "")

        msg = SoundEvent()
        msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
        msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
        msg.header.frame_id = self.frame_id
        # live_doa.py gives degrees, 0..360, anticlockwise from the board's USB edge.
        msg.azimuth = float(wrap_pi(math.radians(az_deg) + self.yaw_offset))
        msg.azimuth_std = float(math.radians(std_deg))
        msg.confidence = float(conf)
        msg.level_db = float(ev["level_dbfs"])
        msg.method = self.method
        msg.type = "keyword" if keyword else "sound"
        msg.keyword = keyword                       # "marco", "polo" or empty
        self.pub.publish(msg)
        self.published += 1
        note = ""
        if key == "robust" and ev["robust_label"] not in ("all", ""):
            note = f"  [{ev['robust_label']}]"
        if keyword:
            self.keywords_found += 1
            note += f"  keyword {keyword.upper()} ({ev['keyword_conf']:.2f})"
            if ev.get("late_word_s") is not None:
                note += f"  [word {ev['late_word_s']:.2f} s after the sound started: measured there]"
            if ev.get("first_look"):
                az0, conf0 = ev["first_look"]
                az0 = math.degrees(wrap_pi(math.radians(az0) + self.yaw_offset))
                note += (f"  [voice window; first {ld.WIN_POST_MS:g} ms said {az0:+.1f} deg, "
                         f"confidence {conf0:.2f}]")
        else:
            # A game word that was heard but not counted (too unsure, or it started too long
            # before or after this sound) is still shown, so the limits can be tuned.
            words = self.spotter.words if self.spotter is not None else ()
            near = [w for w in ev.get("heard") or [] if w["word"] in words]
            if near:
                note += "  (heard " + ", ".join(f"{w['word']} {w['conf']:.2f}" for w in near) + ": not counted)"
        self.get_logger().info(
            f"#{self.published}: {math.degrees(msg.azimuth):+6.1f} deg  "
            f"(+-{math.degrees(msg.azimuth_std):.1f})  confidence {msg.confidence:.2f}  "
            f"level {msg.level_db:.0f} dBFS{note}")

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            if self.overflows:
                self.get_logger().warning(f"{self.overflows} audio overflow(s): some samples were lost.")


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AudioNode()
        rclpy.spin(node)                            # hand control to ROS 2 until Ctrl+C
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
