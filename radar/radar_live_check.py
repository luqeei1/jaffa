#!/usr/bin/env python3
"""
radar_live_check.py - keeps watching the LD2450 radar while you change the wiring, and says what is wrong.

Leave it running, move wires, and watch the status line. It survives the USB cable being unplugged and
plugged back in, and prints a "CHANGED" line (with a terminal bell) whenever the state changes.

    python3 radar/radar_live_check.py                  default port and 256000 baud
    python3 radar/radar_live_check.py --port /dev/ttyUSB1
    python3 radar/radar_live_check.py --query          also tests the adapter TX -> radar RX wire
    python3 radar/radar_live_check.py --no-scan        do not try other baud rates on garbage

States, from worst to best
    NO PORT   the USB-serial adapter is not plugged in (or a different one is: see --port)
    PORT ERR  the port exists but cannot be opened (busy: is radar_publisher running? or permissions)
    SILENT    the port is open but not one byte arrives. The LD2450 streams ~10 frames/s as soon as it
              has power, so: no 5 V / GND at the radar, radar TX not on the adapter RX (yellow on FTDI
              TTL-232R cables), or the radar GND not shared with the adapter GND.
    NOISE     bytes arrive but no valid frames: wrong baud rate (the script scans others), a loose TX
              wire, missing common ground, or the wrong logic level.
    OK        valid frames: shows the frame rate and the targets (x left/right, y forward, in metres).

--query sends the LD2450 "enable configuration" command and then "end configuration" (it changes no
settings). An ACK proves the adapter TX -> radar RX wire works too. The radar does not need that wire
just to stream, so a missing ACK alone is not a fault.

Needs pyserial (system python3 has it). Stop with Ctrl+C.
"""
import argparse
import os
import shutil
import sys
import time

import serial

DEFAULT_PORT = "/dev/serial/by-id/usb-FTDI_TTL232RG-VIP_FTU7BYWY-if00-port0"
BAUDS = (256000, 115200, 460800, 230400, 57600, 38400, 19200, 9600)

HEADER = bytes.fromhex("AAFF0300")
TRAILER = bytes.fromhex("55CC")
FRAME_LEN = 30
ACK_HEADER = bytes.fromhex("FDFCFBFA")
ENABLE_CFG = bytes.fromhex("FDFCFBFA0400FF00010004030201")
END_CFG = bytes.fromhex("FDFCFBFA0200FE0004030201")

HINTS = {
    "NO PORT": "plug in the USB-serial adapter (or pass --port)",
    "PORT ERR": "port busy or no permission: stop radar_publisher / other readers",
    "SILENT": "no bytes at all: check 5 V + GND at the radar, radar TX -> adapter RX, shared GND",
    "NOISE": "bytes but no frames: wrong baud, loose TX, no shared GND or wrong logic level",
    "OK": "",
}


def sign_mag(raw):
    """Bit 15 set = positive, clear = negative, low 15 bits = magnitude (mm)."""
    mag = raw & 0x7FFF
    return mag if raw & 0x8000 else -mag


def targets(frame):
    """(x_m, y_m) for each active slot of one 30-byte frame."""
    out = []
    for k in range(3):
        o = 4 + 8 * k
        xr = frame[o] | frame[o + 1] << 8
        yr = frame[o + 2] | frame[o + 3] << 8
        if (xr & 0x7FFF) or (yr & 0x7FFF):
            out.append((sign_mag(xr) / 1000.0, sign_mag(yr) / 1000.0))
    return out


def split_frames(buf):
    """Pull complete frames off the front of buf. Returns (frames, rest)."""
    frames = []
    while True:
        i = buf.find(HEADER)
        if i < 0:
            return frames, buf[-(len(HEADER) - 1):]
        buf = buf[i:]
        if len(buf) < FRAME_LEN:
            return frames, buf
        if buf[FRAME_LEN - 2:FRAME_LEN] != TRAILER:
            buf = buf[1:]
            continue
        frames.append(bytes(buf[:FRAME_LEN]))
        buf = buf[FRAME_LEN:]


def listen(ser, seconds):
    """Read for `seconds`. Returns (byte count, frames, raw bytes)."""
    raw = bytearray()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        raw += ser.read(512)
    frames, _ = split_frames(bytearray(raw))
    return len(raw), frames, bytes(raw)


def scan_bauds(port, skip):
    """Try the other baud rates briefly. Returns the first one that gives valid frames, or None."""
    for b in BAUDS:
        if b == skip:
            continue
        try:
            with serial.Serial(port, b, timeout=0.05) as s:
                s.reset_input_buffer()
                _, frames, _ = listen(s, 0.6)
        except serial.SerialException:
            return None
        if frames:
            return b
    return None


def query(ser):
    """Send enable-config, look for an ACK, then end-config. Returns True if the radar answered."""
    ser.reset_input_buffer()
    ser.write(ENABLE_CFG)
    _, _, raw = listen(ser, 0.4)
    ser.write(END_CFG)
    time.sleep(0.1)
    ser.reset_input_buffer()
    return ACK_HEADER in raw


def io_state(ser):
    """What the FTDI's spare inputs say about the cable's I/O supply.

    On the TTL-232RG-VIP the red wire is the I/O supply INPUT. DSR/DCD/RI are not wired out and have
    internal pull-ups, so with the I/O side powered they read inactive (False). All four reading active
    means the I/O side has no supply: red wire not fed, and no radar TX idling high on the yellow wire
    (which can back-power it, which is how this cable worked before without the red wire).
    """
    try:
        lines = (ser.cts, ser.dsr, ser.cd, ser.ri)
    except (serial.SerialException, OSError):
        return "cable I/O: ?"
    if all(lines):
        return "cable I/O unpowered: radar TX not reaching yellow wire"
    return "cable I/O powered, but radar sends nothing"


def fmt_targets(tg):
    if not tg:
        return "no targets"
    return "  ".join(f"[x {x:+.2f} y {y:.2f} m]" for x, y in tg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=256000)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds per status update (default 1)")
    ap.add_argument("--query", action="store_true", help="also test adapter TX -> radar RX with a config ACK")
    ap.add_argument("--no-scan", action="store_true", help="do not scan other baud rates on NOISE")
    args = ap.parse_args()

    tty = sys.stdout.isatty()
    print(f"Watching {args.port} @ {args.baud}. Change the hardware; Ctrl+C to stop.\n")

    state, ser, noise_count, last_query = None, None, 0, 0.0

    def report(new, detail):
        nonlocal state
        stamp = time.strftime("%H:%M:%S")
        if new != state:
            if tty:
                print("\r\033[K", end="")
            hint = f"  -> {HINTS[new]}" if HINTS[new] else ""
            print(f"{stamp} CHANGED {state or '-'} -> {new}{hint}\a", flush=True)
            state = new
        line = f"{stamp} {new:8s} {detail}"
        if tty:
            width = shutil.get_terminal_size((80, 20)).columns - 1
            print("\r\033[K" + line[:width], end="", flush=True)
        else:
            print(line, flush=True)

    try:
        while True:
            if ser is None:
                if not os.path.exists(args.port):
                    report("NO PORT", args.port)
                    time.sleep(args.interval)
                    continue
                try:
                    ser = serial.Serial(args.port, args.baud, timeout=0.05)
                    ser.reset_input_buffer()
                except serial.SerialException as e:
                    report("PORT ERR", str(e))
                    ser = None
                    time.sleep(args.interval)
                    continue
            try:
                n, frames, raw = listen(ser, args.interval)
            except (serial.SerialException, OSError):
                ser.close()
                ser = None
                report("NO PORT", "adapter unplugged")
                continue

            if frames:
                noise_count = 0
                rate = len(frames) / args.interval
                detail = f"{rate:4.1f} frames/s  {n} B/s  {fmt_targets(targets(frames[-1]))}"
                if args.query and time.monotonic() - last_query > 5:
                    last_query = time.monotonic()
                    detail += "  | RX wire: " + ("ACK ok" if query(ser) else "no ACK")
                report("OK", detail)
            elif n == 0:
                noise_count = 0
                report("SILENT", "0 bytes  | " + io_state(ser))
            else:
                noise_count += 1
                report("NOISE", f"{n} B/s, no valid frames, first bytes {raw[:12].hex(' ')}")
                if not args.no_scan and noise_count == 3:
                    ser.close()
                    ser = None
                    found = scan_bauds(args.port, args.baud)
                    if tty:
                        print("\r\033[K", end="")
                    if found:
                        print(f"  baud scan: valid frames at {found} -> switching to it", flush=True)
                        args.baud = found
                    else:
                        print("  baud scan: no valid frames at any baud -> wiring / ground / logic level",
                              flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        if ser is not None:
            ser.close()


if __name__ == "__main__":
    main()
