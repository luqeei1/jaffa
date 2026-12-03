#!/usr/bin/env python3
"""Watch the L2 lidar driver's UDP socket and record what the driver is doing when it falls behind.

    python3 marco_search/scripts/lidar_watch.py [log file]      (run_demo.sh starts it in window "lidar")

Why: RKO-LIO's pose runs away when the driver stops reading its socket (30 Nov: 7.4 MB queued, i.e.
~7 s of stale data, and ~720 packets/s dropped), although on its own the driver drains a 6.5 MB backlog
in under 0.5 s. So something in the full system holds it up. Every second this reads the socket's
queue and drop counter from /proc/net/udp. While data is queued (> BACKLOG_KB) it logs, once a second:
each driver thread's state and kernel wait channel (what it is blocked in), per-core load and the
busiest processes. Otherwise one heartbeat line every 10 s. Read-only: it changes nothing.
"""
import os
import sys
import time

PORT = 6202          # unitree_lidar_ros2 UDP port (lidar.launch.py)
BACKLOG_KB = 256     # more than ~0.25 s of lidar data waiting = the driver is behind
HEARTBEAT_S = 10


def udp_socket(port):
    """(rx_queue bytes, drops, inode) of the socket bound to `port`, or None."""
    for path in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            lines = open(path).read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if int(f[1].split(":")[1], 16) == port:
                return int(f[4].split(":")[1], 16), int(f[-1]), f[9]
    return None


def pid_of_inode(inode):
    target = f"socket:[{inode}]"
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    return int(pid)
        except OSError:
            continue
    return None


def read(path, default=""):
    try:
        return open(path).read()
    except OSError:
        return default


def cpu_times():
    """{core: (busy, total)} jiffies."""
    out = {}
    for line in read("/proc/stat").splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            v = list(map(int, line.split()[1:8]))
            out[line.split()[0]] = (sum(v) - v[3] - v[4], sum(v))
    return out


def proc_name(pid, comm):
    """Readable name: the program, or for python the script/module it runs (comm says "MainThread")."""
    args = [a for a in read(f"/proc/{pid}/cmdline").split("\0") if a]
    for a in args[:4]:
        base = os.path.basename(a)
        if base and not base.startswith("python") and not base.startswith("-"):
            return base[:24]
    return comm


def proc_ticks():
    """{pid: (utime+stime, name)} for every process."""
    out = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        s = read(f"/proc/{pid}/stat")
        if not s:
            continue
        name = proc_name(pid, s[s.index("(") + 1:s.rindex(")")])
        f = s[s.rindex(")") + 2:].split()
        out[int(pid)] = (int(f[11]) + int(f[12]), name)
    return out


def threads(pid):
    """One entry per driver thread: name, state, core, CPU ticks, kernel wait channel."""
    out = []
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return out
    for tid in tids:
        s = read(f"/proc/{pid}/task/{tid}/stat")
        if not s:
            continue
        name = s[s.index("(") + 1:s.rindex(")")]
        f = s[s.rindex(")") + 2:].split()
        wchan = read(f"/proc/{pid}/task/{tid}/wchan", "?").strip() or "-"
        out.append(f"{tid}:{name}:{f[0]}:cpu{f[36]}:t{int(f[11]) + int(f[12])}:{wchan}")
    return out


def main():
    log = open(sys.argv[1], "a", buffering=1) if len(sys.argv) > 1 else sys.stdout
    say = lambda msg: log.write(time.strftime("%H:%M:%S ") + msg + "\n")  # noqa: E731
    say(f"lidar_watch: port {PORT}, logging details while more than {BACKLOG_KB} KB is queued")
    pid = inode = None
    last_drops = None
    last_beat = 0.0
    cpu0, procs0 = cpu_times(), proc_ticks()
    while True:
        time.sleep(1.0)
        sock = udp_socket(PORT)
        if sock is None:
            if pid is not None:
                say("driver socket gone")
            pid = inode = last_drops = None
            continue
        queued, drops, ino = sock
        if ino != inode:
            inode, pid, last_drops = ino, pid_of_inode(ino), drops
            say(f"driver socket found: pid {pid}")
        new_drops, last_drops = drops - last_drops, drops
        cpu1, procs1 = cpu_times(), proc_ticks()
        now = time.monotonic()
        behind = queued > BACKLOG_KB * 1024 or new_drops > 0
        if behind:
            load = " ".join(f"{c[3:]}:{100 * (cpu1[c][0] - cpu0[c][0]) // max(1, cpu1[c][1] - cpu0[c][1])}%"
                            for c in sorted(cpu1) if c in cpu0)
            busiest = sorted(((procs1[p][0] - procs0[p][0], procs1[p][1]) for p in procs1 if p in procs0),
                             reverse=True)[:6]
            say(f"BEHIND queued {queued // 1024} KB, dropped {new_drops}/s | cores {load} | "
                f"top {', '.join(f'{n}:{t}' for t, n in busiest)}")
            say(f"  driver threads {' '.join(threads(pid)) if pid else '?'}")
        elif now - last_beat >= HEARTBEAT_S:
            say(f"ok queued {queued // 1024} KB, drops total {drops}")
            last_beat = now
        cpu0, procs0 = cpu1, procs1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
