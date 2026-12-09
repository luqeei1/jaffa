#!/usr/bin/env python3
"""Mic array direction test on the robot: how many degrees off is the Polo bearing?

Someone stands at known angles around the robot and claps or says "Polo"; this script reads
audio_node's /marco/audio/sound_event and turns each azimuth into a bearing in base_link exactly as
the belief map does (yaw of the TF base_link -> mic_array_link, which run_demo.sh sets from
MIC_YAW_DEG, plus the azimuth). It then reports, per angle and overall:

  offset    the constant error (circular mean): fix it with MIC_YAW_DEG = current - offset
  spread    what is left after removing the offset (noise, reflections)
  mirrored  whether the board turns the wrong way (left and right swapped): then no yaw fixes it
  front/back confusions (errors near 180 deg)

Needs audio_node running and the mic TF: the whole demo (run_demo.sh, do not start the search), or
just  ros2 launch marco_audio marco_audio.launch.py  (no TF: --mic-yaw-deg is used instead).

  python3 marco_search/scripts/mic_direction_test.py                      # 8 angles, 3 sounds each
  python3 marco_search/scripts/mic_direction_test.py --angles 0,90,180,-90 --sounds 5
  python3 marco_search/scripts/mic_direction_test.py --polo-only           # only sounds heard as "polo"

Angles are in the robot's frame: 0 = straight ahead, +90 = the robot's LEFT, -90 = its RIGHT,
180 = behind. Stand about --distance m from the robot centre, roughly at mic height if you can, with
nothing between you and the robot. Keep the robot still and the room quiet.

Results go to marco_audio/recordings/mic_test_<date>_<time>/ (results.csv, summary.txt).
"""
import argparse
import csv
import math
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------------------- maths (no ROS)


def wrap_deg(a):
    """Angle to -180..180 degrees."""
    return (a + 180.0) % 360.0 - 180.0


def circ_mean_deg(angles):
    """Circular mean of angles in degrees (None for an empty list)."""
    if not angles:
        return None
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return math.degrees(math.atan2(s, c))


def rms_deg(errors):
    return math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else None


def fit(pairs):
    """pairs: [(expected_deg, measured_deg)] in base_link. Fits two models:

    normal:   measured = expected + offset              (a mounting yaw error)
    mirrored: measured = -expected + offset             (the board's angle turns the wrong way)

    Returns a dict with each model's offset and the RMS of what is left (degrees)."""
    out = {}
    for name, sign in (("normal", 1.0), ("mirrored", -1.0)):
        raw = [wrap_deg(m - sign * e) for e, m in pairs]
        off = circ_mean_deg(raw)
        left = [wrap_deg(r - off) for r in raw] if raw else []
        out[name] = {"offset_deg": off, "rms_deg": rms_deg(left)}
    return out


def per_angle(pairs):
    """{expected: dict(n, measured (circular mean), error, spread)} for the sounds at each angle."""
    groups = {}
    for e, m in pairs:
        groups.setdefault(e, []).append(m)
    out = {}
    for e in sorted(groups):
        ms = groups[e]
        mean = circ_mean_deg(ms)
        out[e] = {"n": len(ms), "measured_deg": mean, "error_deg": wrap_deg(mean - e),
                  "spread_deg": rms_deg([wrap_deg(m - mean) for m in ms])}
    return out


def verdict(result, current_yaw_deg):
    """Plain-language conclusion and the suggested MIC_YAW_DEG."""
    normal, mirrored = result["normal"], result["mirrored"]
    if normal["offset_deg"] is None:
        return ["No sounds recorded."], None
    lines = []
    if mirrored["rms_deg"] + 15.0 < normal["rms_deg"]:
        lines.append(f"The board's directions look MIRRORED (left and right swapped): after removing an offset "
                     f"they are {mirrored['rms_deg']:.0f} deg off as a mirror, {normal['rms_deg']:.0f} deg as "
                     f"they are. A yaw change cannot fix that: the azimuth sign (audio_node) or the mic TF "
                     f"(a 180 deg roll) needs changing.")
        return lines, None
    off = normal["offset_deg"]
    new_yaw = wrap_deg(current_yaw_deg - off)
    lines.append(f"Constant offset: {off:+.1f} deg (the bearings point {abs(off):.0f} deg "
                 f"{'anticlockwise / to the left' if off > 0 else 'clockwise / to the right'} of the truth).")
    lines.append(f"Left over after removing it: {normal['rms_deg']:.1f} deg RMS.")
    if abs(off) < 5.0:
        lines.append(f"MIC_YAW_DEG {current_yaw_deg:.0f} is fine (offset under 5 deg).")
        return lines, None
    lines.append(f"Suggested: MIC_YAW_DEG={new_yaw:.0f} (now {current_yaw_deg:.0f}), e.g.\n"
                 f"    MIC_YAW_DEG={new_yaw:.0f} marco_search/scripts/run_demo.sh")
    if normal["rms_deg"] > 30.0:
        lines.append("The spread is large: check the per-angle table for front/back confusions or one bad "
                     "angle (a reflection) before trusting the offset. Repeat with more sounds.")
    return lines, new_yaw


# ---------------------------------------------------------------------------------------- ROS side


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--angles", default="0,45,90,135,180,-135,-90,-45",
                    help="robot-frame angles to test, degrees (0 front, +90 left)")
    ap.add_argument("--sounds", type=int, default=3, help="sounds to record at each angle")
    ap.add_argument("--distance", type=float, default=2.0, help="how far to stand (m), for the prompt only")
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds to wait at one angle")
    ap.add_argument("--min-confidence", type=float, default=0.2, help="ignore sounds below this confidence")
    ap.add_argument("--polo-only", action="store_true", help="only count sounds recognised as 'polo'")
    ap.add_argument("--mic-yaw-deg", type=float, default=180.0,
                    help="mic yaw to assume if the TF base_link -> mic_array_link is not there (run_demo default)")
    ap.add_argument("--topic", default="/marco/audio/sound_event")
    ap.add_argument("--out", default=None, help="results folder (default marco_audio/recordings/mic_test_...)")
    args = ap.parse_args()
    angles = [float(a) for a in args.angles.split(",") if a.strip()]

    import rclpy
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener
    try:
        from marco_audio_msgs.msg import SoundEvent
    except ImportError:
        sys.exit("marco_audio_msgs not found: source ~/marco_demo_ws/install/setup.bash first")

    rclpy.init()
    node = rclpy.create_node("mic_direction_test")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    lock = threading.Lock()
    state = {"collect": None, "events": []}   # collect: the expected angle while recording, else None

    def mic_yaw(frame):
        """Yaw (deg) of base_link <- frame, or None."""
        try:
            tr = tf_buffer.lookup_transform("base_link", frame or "mic_array_link", Time())
        except Exception:
            return None
        q = tr.transform.rotation
        return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def on_event(msg):
        az = math.degrees(msg.azimuth)
        yaw = mic_yaw(msg.header.frame_id)
        used_tf = yaw is not None
        if yaw is None:
            yaw = args.mic_yaw_deg
        bearing = wrap_deg(yaw + az)
        with lock:
            expected = state["collect"]
            if expected is None:
                return
            ok = msg.confidence >= args.min_confidence and (not args.polo_only or msg.keyword == "polo")
            tag = "" if ok else ("  (ignored: low confidence)" if msg.confidence < args.min_confidence
                                 else "  (ignored: not 'polo')")
            print(f"    heard: {bearing:+7.1f} deg in base_link (error {wrap_deg(bearing - expected):+6.1f}), "
                  f"confidence {msg.confidence:.2f}, {msg.keyword or msg.type or 'sound'}{tag}", flush=True)
            if ok:
                state["events"].append({"expected_deg": expected, "measured_deg": round(bearing, 1),
                                        "azimuth_deg": round(az, 1), "mic_yaw_deg": round(yaw, 1),
                                        "tf": used_tf, "confidence": round(msg.confidence, 3),
                                        "azimuth_std_deg": round(math.degrees(msg.azimuth_std), 1),
                                        "level_db": round(msg.level_db, 1), "keyword": msg.keyword,
                                        "method": msg.method, "time": round(time.time(), 2)})

    node.create_subscription(SoundEvent, args.topic, on_event, 20)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()

    # what the setup looks like before we start
    time.sleep(2.0)
    yaw0 = mic_yaw("mic_array_link")
    publishers = node.count_publishers(args.topic)
    print(f"\nMic direction test: {len(angles)} angles x {args.sounds} sounds, stand ~{args.distance:g} m away.")
    print(f"  audio_node publishers on {args.topic}: {publishers}"
          + ("   <-- none: start the demo or marco_audio.launch.py first" if publishers == 0 else ""))
    print(f"  mic yaw (TF base_link -> mic_array_link): "
          + (f"{yaw0:+.1f} deg" if yaw0 is not None else f"NO TF, assuming --mic-yaw-deg {args.mic_yaw_deg:+.0f}"))
    current_yaw = yaw0 if yaw0 is not None else args.mic_yaw_deg

    def where(a):
        a = wrap_deg(a)
        names = {0: "straight AHEAD", 90: "the robot's LEFT", -90: "the robot's RIGHT", 180: "BEHIND",
                 -180: "BEHIND", 45: "front-left", -45: "front-right", 135: "back-left", -135: "back-right"}
        return names.get(int(round(a)), "")

    # one reader for all keyboard input: Enter starts an angle, Enter while recording skips the rest of it
    keys = queue.Queue()

    def read_keys():
        for line in sys.stdin:
            keys.put(line)
        keys.put(None)                      # end of input
    threading.Thread(target=read_keys, daemon=True).start()

    def wait_enter():
        if keys.get() is None:
            raise EOFError

    try:
        for a in angles:
            print(f"\n=== {a:+.0f} deg  {where(a)}: stand {args.distance:g} m away, facing the robot.")
            print("    Press Enter, then clap or say 'Polo' "
                  f"{args.sounds} times, about 2 s apart (Enter again to skip)... ", end="", flush=True)
            wait_enter()
            with lock:
                state["collect"] = a
                start_n = len(state["events"])
            t0 = time.time()
            while time.time() - t0 < args.timeout:
                with lock:
                    got = len(state["events"]) - start_n
                if got >= args.sounds:
                    break
                try:
                    if keys.get(timeout=0.1) is None:
                        raise EOFError
                    break                           # Enter: skip the rest of this angle
                except queue.Empty:
                    pass
            with lock:
                state["collect"] = None
                got = len(state["events"]) - start_n
            print(f"    {got} sound(s) recorded at {a:+.0f} deg" + ("" if got else "  <-- nothing usable heard"))
            time.sleep(1.0)        # let a late event from this angle arrive before the next prompt
    except (KeyboardInterrupt, EOFError):
        print("\nStopped early: results so far.")

    with lock:
        events = list(state["events"])
    pairs = [(e["expected_deg"], e["measured_deg"]) for e in events]
    table = per_angle(pairs)
    result = fit(pairs)
    lines, _new_yaw = verdict(result, current_yaw)

    report = ["", "angle   sounds  measured   error   spread"]
    for e, r in table.items():
        flag = "  <-- front/back?" if abs(r["error_deg"]) > 135 else ("  <-- off" if abs(r["error_deg"]) > 30 else "")
        report.append(f"{e:+6.0f}  {r['n']:6d}  {r['measured_deg']:+8.1f}  {r['error_deg']:+6.1f}  "
                      f"{r['spread_deg']:6.1f}{flag}")
    if pairs:
        report.append(f"\nfit, as measured: offset {result['normal']['offset_deg']:+.1f} deg, "
                      f"{result['normal']['rms_deg']:.1f} deg RMS left")
        report.append(f"fit, mirrored:    offset {result['mirrored']['offset_deg']:+.1f} deg, "
                      f"{result['mirrored']['rms_deg']:.1f} deg RMS left")
    report.append("")
    report += lines
    text = "\n".join(report)
    print(text)

    if events:
        out = Path(args.out) if args.out else (Path(__file__).resolve().parents[2] / "marco_audio" / "recordings"
                                              / datetime.now().strftime("mic_test_%Y%m%d_%H%M%S"))
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(events[0]))
            w.writeheader()
            w.writerows(events)
        (out / "summary.txt").write_text(
            f"mic_direction_test {datetime.now():%Y-%m-%d %H:%M}, mic yaw {current_yaw:+.1f} deg, "
            f"min confidence {args.min_confidence}, polo only {args.polo_only}\n{text}\n")
        print(f"\nSaved: {out}/results.csv, summary.txt")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
