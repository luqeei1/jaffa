#!/usr/bin/env python3
"""
test_ldk2450_jetson.py - checks the HLK-LD2450 radar over a USB-UART adapter on the Jetson Orin Nano,
and can stream and plot its presence detections live. Presence only: speed and direction are not shown.

Wiring (LD2450 -> USB-UART adapter plugged into the Jetson, shows up as /dev/ttyUSB1)
    5V  -> external 5 V supply (needs > 200 mA, ~120 mA typical)
    GND -> external supply GND and adapter GND (the grounds must be shared)
    TX  -> adapter RX
    RX  -> leave unconnected (this script only listens)
    256000 baud, 8N1. The LD2450 uses 3.3 V logic: set the adapter to 3.3 V if it has a jumper.
    To use the Jetson header UART instead (sensor TX -> pin 10, GND -> pin 9), pass --port /dev/ttyTHS1.

Modes
    python3 test_ld2450_jetson.py                one-off check: do valid frames arrive?
    python3 test_ld2450_jetson.py --stream       print every frame until Ctrl+C
    python3 test_ld2450_jetson.py --plot         live window: top-down view + distance over time
    python3 test_ld2450_jetson.py --plot --demo  the same window with made-up data (no sensor needed)
    python3 test_ld2450_jetson.py --web          the same live view as a web page, for SSH / VS Code Remote
                                                  (open http://localhost:8050 on your laptop)

Options
    --port /dev/ttyUSB1   --baud 256000   --seconds 5 (check mode)
    --window 30 (seconds of history in the plot)   --range 6 (max distance shown, m)

Frame format (30 bytes, ~10 Hz): AA FF 03 00 | 3 x [x, y, speed, resolution] | 55 CC
    x and y are little-endian sign-magnitude values in mm: bit 15 set = positive, clear = negative,
    low 15 bits = magnitude. A slot with zero magnitude in both x and y means "no target".
    There is no checksum, so a frame is accepted when the header and the 55 CC trailer line up.
    Speed and resolution are read past and not used.

Notes
    Stop anything else using the port first (e.g. the radar_publisher node).
"""
import argparse
import collections
import math
import os
import random
import sys
import threading
import time

import serial

HEADER = bytes([0xAA, 0xFF, 0x03, 0x00])
TRAILER = bytes([0x55, 0xCC])
FRAME_LEN = 30
N_TARGETS = 3
DEFAULT_BAUD = 256000      # UART setting from the PC script (LD2450 default, 8N1)
FOV_HALF_DEG = 60.0        # horizontal field of view is +/-60 deg (check your datasheet)
MAX_RANGE_M = 6.0          # about 6 m
C_TARGETS = ["#2f6fd6", "#e8710a", "#2a9d5c"]
C_GRID = "#c8ccd2"


# ---------------------------------------------------------------- framing and decoding

def split_frames(buf):
    """Pull complete frames out of buf.
    Returns (frames, leftover bytes, junk byte count, bad frame count).
    A 'bad' frame is a header whose 55 CC trailer isn't where it should be."""
    frames, junk, bad = [], 0, 0
    while True:
        i = buf.find(HEADER)
        if i < 0:
            keep = len(HEADER) - 1  # a header might be split across reads
            junk += max(0, len(buf) - keep)
            return frames, buf[-keep:], junk, bad
        junk += i
        buf = buf[i:]
        if len(buf) < FRAME_LEN:
            return frames, buf, junk, bad
        if buf[FRAME_LEN - 2:FRAME_LEN] != TRAILER:
            bad += 1
            junk += 1
            buf = buf[1:]
            continue
        frames.append(bytes(buf[:FRAME_LEN]))
        buf = buf[FRAME_LEN:]


def sign_mag(raw):
    """Datasheet convention: bit 15 set = positive, clear = negative, low 15 bits = magnitude."""
    mag = raw & 0x7FFF
    return mag if raw & 0x8000 else -mag


def decode(frame):
    """Turn a good 30-byte frame into {'targets': [...]} with position only."""
    targets = []
    for k in range(N_TARGETS):
        o = 4 + 8 * k
        xr = frame[o] | frame[o + 1] << 8
        yr = frame[o + 2] | frame[o + 3] << 8
        active = bool((xr & 0x7FFF) or (yr & 0x7FFF))
        x_m, y_m = sign_mag(xr) / 1000.0, sign_mag(yr) / 1000.0
        targets.append({
            "active": active,
            "x_m": x_m,
            "y_m": y_m,
            "dist_m": math.hypot(x_m, y_m),
            "angle_deg": math.degrees(math.atan2(x_m, y_m)),
        })
    return {"targets": targets}


def presence(sample):
    """Return (number of targets in view, distance of the nearest one in m or None)."""
    dists = [t["dist_m"] for t in sample["targets"] if t["active"]]
    return len(dists), (min(dists) if dists else None)


def format_sample(s):
    count, nearest = presence(s)
    if not count:
        return "Nobody detected"
    parts = [f"T{i + 1} {t['dist_m']:.2f} m at {t['angle_deg']:+.0f} deg"
             for i, t in enumerate(s["targets"]) if t["active"]]
    return f"{count} target(s), nearest {nearest:.2f} m | " + " | ".join(parts)


# ---------------------------------------------------------------- check mode (RX test)

def listen(ser, seconds, verbose=True):
    """Read for `seconds`. Returns (total bytes, frames, junk bytes, bad frames, first raw bytes)."""
    buf, frames, junk, bad, total, first_raw = bytearray(), [], 0, 0, 0, b""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        chunk = ser.read(256)
        if not chunk:
            continue
        total += len(chunk)
        if len(first_raw) < 64:
            first_raw += chunk[:64 - len(first_raw)]
        buf += chunk
        new, buf, j, b = split_frames(buf)
        junk += j
        bad += b
        for f in new:
            frames.append(f)
            if verbose:
                print(f"  [OK ] {format_sample(decode(f))}")
    return total, frames, junk, bad, first_raw


def run_check(args):
    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.1)
    except serial.SerialException as e:
        print(f"FAIL: can't open {args.port}: {e}")
        print("      Is the USB-UART adapter plugged in (ls /dev/ttyUSB*)? Is something else using it")
        print("      (radar_publisher)? Are you in the 'dialout' group?")
        return 2
    ser.reset_input_buffer()

    print(f"Listening on {args.port} @ {args.baud} for {args.seconds:.0f} s ...")
    total, frames, junk, bad, first_raw = listen(ser, args.seconds)
    ser.close()
    print()
    print(f"  bytes received : {total}")
    print(f"  valid frames   : {len(frames)}")
    print(f"  bad frames     : {bad} (header found, trailer missing)")
    print(f"  unframed bytes : {junk}")
    if first_raw:
        print(f"  first bytes    : {first_raw.hex(' ')}")

    if frames:
        print(f"\nRESULT: PASS - {len(frames) / args.seconds:.1f} valid frames/s (expect about 10).")
        return 0
    if total == 0:
        print("\nRESULT: FAIL - no bytes at all. Check 5 V on the sensor (blue RUN LED on), that GND is")
        print("shared with the USB-UART adapter, and that sensor TX goes to the adapter's RX.")
        return 1
    print("\nRESULT: FAIL - bytes arrive but no valid frames. Check that the baud rate is 256000, that the")
    print("wires are firm, and that the 5 V supply is steady (the sensor draws ~120 mA, peaks above 200 mA).")
    return 1


# ---------------------------------------------------------------- data sources for stream / plot

class Source(threading.Thread):
    """Background reader. Decoded samples (dicts with a 't' timestamp) collect in self.samples."""

    def __init__(self, label):
        super().__init__(daemon=True)
        self.label = label
        self.samples = collections.deque(maxlen=20000)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.bytes = self.good = self.bad = 0
        self.error = None
        self.started_at = time.monotonic()

    def push(self, sample):
        sample["t"] = time.monotonic()
        with self.lock:
            self.samples.append(sample)

    def snapshot(self):
        with self.lock:
            return list(self.samples)

    def stop(self):
        self.stop_event.set()


class SerialSource(Source):
    def __init__(self, port, baud):
        super().__init__(f"{port} @ {baud}")
        self.ser = serial.Serial(port, baud, timeout=0.1)

    def run(self):
        buf = bytearray()
        try:
            self.ser.reset_input_buffer()
            while not self.stop_event.is_set():
                chunk = self.ser.read(256)
                if not chunk:
                    continue
                self.bytes += len(chunk)
                buf += chunk
                frames, buf, _, bad = split_frames(buf)
                self.bad += bad
                for f in frames:
                    self.good += 1
                    self.push(decode(f))
        except serial.SerialException as e:  # e.g. cable or wire came loose mid-run
            self.error = str(e)
        finally:
            self.ser.close()


def _blank_target():
    return {"active": False, "x_m": 0.0, "y_m": 0.0, "dist_m": 0.0, "angle_deg": 0.0}


def _put(targets, i, x, y):
    x += random.gauss(0, 0.02)
    y += random.gauss(0, 0.02)
    targets[i].update(active=True, x_m=x, y_m=y, dist_m=math.hypot(x, y),
                      angle_deg=math.degrees(math.atan2(x, y)))


class DemoSource(Source):
    """Made-up presence data at 10 Hz, 30 s loop: A walks in and stands, B arrives,
    A walks out, B leaves, then the room is empty."""

    def __init__(self):
        super().__init__("demo data")

    def run(self):
        t0 = time.monotonic()
        while not self.stop_event.is_set():
            t = (time.monotonic() - t0) % 30.0
            targets = [_blank_target() for _ in range(N_TARGETS)]
            if t < 10:
                f = t / 10
                _put(targets, 0, -1.5 + 1.8 * f, 5.5 - 3.5 * f)       # A walks in
            elif t < 22:
                _put(targets, 0, 0.3, 2.0)                             # A stands still
                if t >= 12:
                    _put(targets, 1, -1.2, 3.8)                        # B arrives and stands
            elif t < 26:
                f = (t - 22) / 4
                _put(targets, 0, 0.3 - 0.3 * f, 2.0 + 3 * f)           # A walks out
                _put(targets, 1, -1.2, 3.8)
            elif t < 28:
                _put(targets, 1, -1.2, 3.8)                            # B still there
            self.bytes += FRAME_LEN
            self.good += 1
            self.push({"targets": targets})
            time.sleep(0.1)


def open_source(args):
    if args.demo:
        return DemoSource()
    try:
        return SerialSource(args.port, args.baud)
    except serial.SerialException as e:
        print(f"FAIL: can't open {args.port}: {e}")
        print("      Is the USB-UART adapter plugged in (ls /dev/ttyUSB*)? Is something else using it")
        print("      (radar_publisher)? Are you in the 'dialout' group?")
        return None


# ---------------------------------------------------------------- stream mode

def run_stream(source):
    print(f"Streaming from {source.label}. Ctrl+C to stop.")
    seen, last_data = 0, time.monotonic()
    try:
        while True:
            time.sleep(0.05)
            if source.error:
                print(f"Serial error: {source.error}")
                return
            snap = source.snapshot()
            fresh = snap[seen:] if len(snap) >= seen else snap
            seen = len(snap)
            for s in fresh:
                print(time.strftime("%H:%M:%S") + "  " + format_sample(s), flush=True)
                last_data = time.monotonic()
            if time.monotonic() - last_data > 3:
                print(f"  ... no frames for 3 s (bytes received so far: {source.bytes}, "
                      f"good frames: {source.good}, bad: {source.bad})")
                last_data = time.monotonic()
    except KeyboardInterrupt:
        print()
    except BrokenPipeError:  # output piped into e.g. head, which has exited
        sys.stdout = open(os.devnull, "w")


# ---------------------------------------------------------------- plot mode

def build_view(source, window_s=30.0, max_range=MAX_RANGE_M):
    """Create the live figure. Returns (fig, update); call update() to redraw from source."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(13, 7.2))
    try:
        fig.canvas.manager.set_window_title("LD2450 presence - live")
    except AttributeError:
        pass
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.2], left=0.03, right=0.97,
                  top=0.84, bottom=0.07, wspace=0.12)

    # Field of view, top-down. 0 deg points straight out of the sensor.
    ax_fov = fig.add_subplot(gs[0, 0], projection="polar")
    ax_fov.set_theta_zero_location("N")
    ax_fov.set_theta_direction(-1)
    ax_fov.set_thetamin(-FOV_HALF_DEG)
    ax_fov.set_thetamax(FOV_HALF_DEG)
    ax_fov.set_rlim(0, max_range)
    ticks = list(range(1, int(max_range) + 1))
    ax_fov.set_rticks(ticks)
    ax_fov.set_yticklabels([f"{r} m" for r in ticks], fontsize=9, color="#555")
    ax_fov.set_xticks(np.radians([-60, -30, 0, 30, 60]))
    ax_fov.grid(color=C_GRID, lw=0.8)
    ax_fov.set_title("Top-down view of the 120° field (sensor at centre)",
                     fontsize=10.5, loc="left", color="#333", pad=18)
    ax_fov.plot([0], [0], marker="^", ms=12, color="#111", zorder=5)
    dots = [ax_fov.plot([], [], "o", ms=18, color=C_TARGETS[i], alpha=0.9, zorder=6)[0]
            for i in range(N_TARGETS)]
    labels = [ax_fov.text(0, 0, "", fontsize=10, color=C_TARGETS[i], fontweight="bold",
                          ha="center", va="bottom") for i in range(N_TARGETS)]

    # Distance over time, one line per target
    ax_d = fig.add_subplot(gs[0, 1])
    ax_d.set_title("Distance from sensor (m), per target", fontsize=10.5, loc="left", color="#333")
    ax_d.grid(color=C_GRID, lw=0.6)
    for side in ("top", "right"):
        ax_d.spines[side].set_visible(False)
    ax_d.tick_params(labelsize=9)
    ax_d.set_xlim(-window_s, 0)
    ax_d.set_ylim(0, max_range * 1.05)
    ax_d.set_xlabel("seconds ago", fontsize=9)
    lines = [ax_d.plot([], [], color=C_TARGETS[i], lw=2.5, label=f"T{i + 1}")[0]
             for i in range(N_TARGETS)]
    ax_d.legend(loc="upper left", fontsize=9, frameon=False, ncol=3)

    status = fig.text(0.03, 0.94, "", fontsize=20, fontweight="bold", va="center")
    detail = fig.text(0.03, 0.895, "", fontsize=11, color="#333", va="center")
    info = fig.text(0.97, 0.94, "", fontsize=9, color="#666", ha="right", va="center")
    nan = float("nan")

    def clear_dots():
        for d, lb in zip(dots, labels):
            d.set_data([], [])
            lb.set_text("")

    def update(_frame=None):
        now = time.monotonic()
        snap = source.snapshot()
        results = [s for s in snap if s["t"] >= now - window_s]
        latest = snap[-1] if snap else None
        recent = [s for s in snap if s["t"] >= now - 2.0]
        rate = len(recent) / min(2.0, max(0.1, now - source.started_at))
        info.set_text(f"{source.label}\n{rate:.1f} frames/s   good {source.good}   bad {source.bad}"
                      f"   bytes {source.bytes}")

        ts = [s["t"] - now for s in results]
        for i in range(N_TARGETS):
            lines[i].set_data(ts, [s["targets"][i]["dist_m"] if s["targets"][i]["active"] else nan
                                   for s in results])

        if source.error:
            status.set_text("SERIAL ERROR")
            status.set_color("#b42318")
            detail.set_text(f"{source.error} - is the wire still connected?")
            clear_dots()
            return []
        if latest is None or now - latest["t"] > 2.0:
            waited = now - (latest["t"] if latest else source.started_at)
            status.set_text("NO DATA")
            status.set_color("#b42318")
            detail.set_text(f"nothing from the sensor for {waited:.0f} s - check 5 V, shared GND, "
                            f"sensor TX -> adapter RX, and baud rate")
            clear_dots()
            return []

        count, nearest = presence(latest)
        if count:
            status.set_text("Presence detected")
            status.set_color("#2f6fd6")
            detail.set_text(f"{count} target{'s' if count != 1 else ''} in view   |   nearest {nearest:.2f} m")
        else:
            status.set_text("Nobody detected")
            status.set_color("#6b7280")
            detail.set_text("no targets in the field of view")

        for i, t in enumerate(latest["targets"]):
            if t["active"]:
                th = math.radians(t["angle_deg"])
                dots[i].set_data([th], [t["dist_m"]])
                labels[i].set_position((th, t["dist_m"] + 0.35))
                labels[i].set_text(f"T{i + 1}  {t['dist_m']:.2f} m")
            else:
                dots[i].set_data([], [])
                labels[i].set_text("")
        return []

    return fig, update


WEB_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LD2450 presence - live</title>
<style>
  body { margin: 0; background: #ffffff; font: 14px system-ui, sans-serif; color: #333; }
  main { max-width: 1400px; margin: 0 auto; padding: 12px 16px; }
  img { width: 100%; height: auto; display: block; }
  #note { color: #b42318; min-height: 1.2em; margin: 4px 0; }
</style></head>
<body><main>
  <div id="note"></div>
  <img id="view" src="frame.png" alt="Live LD2450 presence view">
</main>
<script>
  const img = document.getElementById('view'), note = document.getElementById('note');
  async function tick() {
    try {
      const r = await fetch('frame.png?t=' + Date.now(), {cache: 'no-store'});
      if (!r.ok) throw new Error(r.status);
      const url = URL.createObjectURL(await r.blob()), old = img.src;
      img.onload = () => { if (old.startsWith('blob:')) URL.revokeObjectURL(old); };
      img.src = url;
      note.textContent = '';
    } catch (e) {
      note.textContent = 'Lost connection to the Jetson - is the script still running?';
    }
    setTimeout(tick, 500);
  }
  tick();
</script></body></html>
"""


def run_web(source, window_s, max_range, host, port):
    """Serve the live view as a web page (for SSH / VS Code Remote, where there is no display)."""
    import http.server
    import io

    import matplotlib
    matplotlib.use("Agg")
    fig, update = build_view(source, window_s, max_range)
    render_lock = threading.Lock()
    page = WEB_PAGE.encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/frame.png"):
                with render_lock:
                    update()
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=90)
                body, ctype = buf.getvalue(), "image/png"
            elif self.path in ("/", "/index.html"):
                body, ctype = page, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):  # keep the terminal quiet
            pass

    try:
        server = http.server.ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        print(f"FAIL: can't serve on {host}:{port}: {e}  (try --http-port with another number)")
        return 2
    print(f"Live view of {source.label}: open http://localhost:{port} in a browser.")
    if host in ("127.0.0.1", "localhost"):
        print("  VS Code Remote-SSH forwards this port to your laptop automatically (see the PORTS tab).")
        print(f"  Plain SSH: ssh -L {port}:localhost:{port} <user>@<jetson>, then open the same address.")
    print("Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


def run_plot(source, window_s, max_range):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No display found (DISPLAY is not set), so a window can't open here.")
        print("  Use --web instead: it serves the same live view as a web page you open in a browser")
        print("  (VS Code Remote-SSH forwards the port to your laptop automatically).")
        print("  Or run --plot from a terminal on the Jetson's own desktop, or connect with ssh -X.")
        return 1
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, update = build_view(source, window_s, max_range)
    anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)  # keep a reference
    print(f"Plotting from {source.label}. Close the window (or Ctrl+C) to stop.")
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    del anim
    return 0


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--seconds", type=float, default=5.0, help="check mode: how long to listen (default 5)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--stream", action="store_true", help="print every frame until Ctrl+C")
    mode.add_argument("--plot", action="store_true", help="live plot window (needs a display)")
    mode.add_argument("--web", action="store_true", help="live view as a web page (works over SSH / VS Code)")
    ap.add_argument("--demo", action="store_true", help="with --stream/--plot/--web: made-up data, no sensor")
    ap.add_argument("--http-port", type=int, default=8050, help="web: port to serve on (default 8050)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="web: address to listen on (default 127.0.0.1; 0.0.0.0 = any device on the network)")
    ap.add_argument("--window", type=float, default=30.0, help="plot: seconds of history (default 30)")
    ap.add_argument("--range", type=float, default=MAX_RANGE_M,
                    help="plot: max distance shown in m (default 6)")
    args = ap.parse_args()

    if not (args.stream or args.plot or args.web):
        if args.demo:
            ap.error("--demo needs --stream, --plot or --web")
        return run_check(args)

    source = open_source(args)
    if source is None:
        return 2
    source.start()
    try:
        if args.web:
            return run_web(source, args.window, args.range, args.host, args.http_port)
        if args.plot:
            return run_plot(source, args.window, args.range)
        run_stream(source)
        return 0
    finally:
        source.stop()


if __name__ == "__main__":
    sys.exit(main())