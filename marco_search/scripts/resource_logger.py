#!/usr/bin/env python3
"""Log what the Jetson spends its CPU, memory, GPU, power and network on during a run, and summarise it.

    resource_logger.py log <runs/latest link> [--interval 5] [--since <unix time>]
        (run_demo.sh starts this in tmux window 8 "res"). Every `interval` s it follows the link to
        the current run folder (SLAM restarts make new folders) and appends to, in that folder:
          resources.csv   one row per sample: per-core CPU %, CPU MHz, RAM, swap, GPU %, temperatures,
                          power (VDD_IN etc.), Ethernet (lidar) + Wi-Fi traffic, disk free, bag size
          processes.csv   one row per busy process per sample: CPU % (of one core, so 6 cores = 600),
                          resident memory, cores it may run on, group (ros / vscode / claude / ...)
        Folders created before --since (the previous run, while the new one is not made yet) are skipped.
    resource_logger.py summary [run folder]     (default: slam/runs/latest)
        Averages, peaks and the per-process / per-group breakdown of a logged run.

Read-only and light (/proc and /sys only, ~1 % of one core). On the Jetson the GPU has no memory of
its own: its buffers (e.g. the TensorRT YOLO engine) are part of "RAM used" but not of any process's
resident memory, so the summary shows RAM used minus the processes' total as "other (GPU, kernel)".
"""
import argparse
import csv
import glob
import math
import os
import shutil
import sys
import time

HZ = os.sysconf('SC_CLK_TCK')
PAGE_MB = os.sysconf('SC_PAGE_SIZE') / 2 ** 20
MIN_CPU, MIN_RSS_MB = 0.5, 30.0      # processes below both are left out of processes.csv
GPU_LOAD = ['/sys/devices/platform/bus@0/17000000.gpu/load', '/sys/devices/platform/17000000.gpu/load',
            '/sys/devices/gpu.0/load']
POWER = '/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*'


def read(path, default=''):
    try:
        with open(path) as f:
            return f.read() or default
    except (OSError, TypeError, ValueError):     # some /sys files fail oddly (cv*-thermal: EAGAIN -> TypeError)
        return default


# ---------------------------------------------------------------------------------------- system
def cpu_jiffies():
    """{'cpu0': (busy, total), ...} for each core."""
    out = {}
    for line in read('/proc/stat').splitlines():
        if line.startswith('cpu') and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            idle = v[3] + v[4]                        # idle + iowait
            out[f[0]] = (sum(v) - idle, sum(v))
    return out


def meminfo():
    m = {}
    for line in read('/proc/meminfo').splitlines():
        k, v = line.split(':', 1)
        m[k] = int(v.split()[0]) / 1024.0             # kB -> MB
    return m


def net_bytes():
    out = {}
    for line in read('/proc/net/dev').splitlines()[2:]:
        name, rest = line.split(':', 1)
        f = rest.split()
        out[name.strip()] = (int(f[0]), int(f[8]))   # rx, tx bytes
    return out


def temperatures():
    out = {}
    for zone in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
        t = read(zone + '/temp').strip()
        if t.lstrip('-').isdigit():
            out[read(zone + '/type').strip().replace('-thermal', '')] = int(t) / 1000.0
    return out


def power_mw():
    """{'VDD_IN': mW, ...} from the INA3221 power monitor."""
    out = {}
    for hw in glob.glob(POWER):
        for label in glob.glob(hw + '/in*_label'):
            n = label.rsplit('/in', 1)[1].split('_')[0]
            mv, ma = read(f'{hw}/in{n}_input').strip(), read(f'{hw}/curr{n}_input').strip()
            if mv.isdigit() and ma.isdigit():
                out[read(label).strip()] = int(mv) * int(ma) / 1000.0
    return out


def gpu_pct():
    for path in GPU_LOAD:
        v = read(path).strip()
        if v.isdigit():
            return int(v) / 10.0                     # 0..1000 -> %
    return float('nan')


def cpu_mhz():
    f = [int(read(p).strip() or 0) / 1000.0
         for p in glob.glob('/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq')]
    return (sum(f) / len(f), min(f)) if f else (float('nan'), float('nan'))


def dir_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total / 2 ** 20


# ---------------------------------------------------------------------------------------- processes
def group_of(args):
    """Who a process belongs to, from its program (and, for interpreters, its script)."""
    prog = os.path.basename(args[0]).lower()
    head = ' '.join(args[:2]).lower()                # program + script: not paths given as arguments
    whole = ' '.join(args).lower()
    if prog == 'claude' or 'claude-code' in head or '.claude/shell-snapshots' in whole:
        return 'claude'                              # Claude Code (also when VS Code started it)
    if 'vscode-server' in head or prog.startswith('code-'):
        return 'vscode'
    if 'expo' in head or prog in ('npm', 'npx') or 'marco_expo' in whole or 'face_detection' in head:
        return 'expo/face'
    if '--ros-args' in whole or '/opt/ros/' in head or 'ros2' in head or '/install/' in head \
            or 'marco' in head or 'run_demo' in head or 'tmux' in prog:
        return 'ros'
    return 'other'


def name_of(pid, comm, args):
    """A readable name: the ROS node name if it has one, else the script or program."""
    for a in args:
        if a.startswith('__node:='):
            return a.split(':=', 1)[1]
    joined = ' '.join(args)
    if 'ros2 bag record' in joined or (len(args) > 2 and args[1].endswith('ros2') and args[2] == 'bag'):
        return 'ros2 bag record'
    if len(args) > 3 and args[1].endswith('ros2') and args[2] in ('launch', 'run'):
        return f'ros2 {args[2]} {args[3]}'
    for a in args[:3]:
        if a.endswith(('.py', '.sh')):
            return os.path.basename(a)
    if args:
        base = os.path.basename(args[0])
        if base in ('python3', 'python', 'node', 'bash', 'sh') and len(args) > 1:
            script = next((a for a in args[1:] if not a.startswith('-')), args[1])
            return f'{base} {os.path.basename(script)}'[:60]
        return base[:60]
    return comm


def processes():
    """{pid: (name, group, cpu jiffies, rss MB, allowed cores)}."""
    out = {}
    for pid in filter(str.isdigit, os.listdir('/proc')):
        stat = read(f'/proc/{pid}/stat')
        if not stat:
            continue
        comm = stat[stat.find('(') + 1:stat.rfind(')')]
        f = stat[stat.rfind(')') + 2:].split()
        jiffies = int(f[11]) + int(f[12])            # utime + stime
        rss_mb = int(f[21]) * PAGE_MB
        args = [a for a in read(f'/proc/{pid}/cmdline').split('\0') if a]
        if not args:
            continue                                 # kernel thread
        cores = ''
        for line in read(f'/proc/{pid}/status').splitlines():
            if line.startswith('Cpus_allowed_list:'):
                cores = line.split(':', 1)[1].strip()
        out[int(pid)] = (name_of(pid, comm, args), group_of(args), jiffies, rss_mb, cores)
    return out


# ---------------------------------------------------------------------------------------- logging
def made_at(run_dir):
    """When a run folder was made: from its name (YYYYMMDD_HHMMSS_<name>, run_odometry.sh), else ctime."""
    try:
        return time.mktime(time.strptime(os.path.basename(run_dir)[:15], '%Y%m%d_%H%M%S'))
    except ValueError:
        return os.path.getctime(run_dir)


def log(args):
    link = os.path.abspath(args.link)
    since = args.since or time.time()
    prev_t, prev_cpu, prev_procs, prev_net = time.monotonic(), cpu_jiffies(), processes(), net_bytes()
    current = None
    print(f'resource_logger: every {args.interval:.0f} s into <{link}>/resources.csv + processes.csv',
          flush=True)
    while True:
        time.sleep(args.interval)
        now_t, cpu, procs, net = time.monotonic(), cpu_jiffies(), processes(), net_bytes()
        dt = now_t - prev_t
        run_dir = os.path.realpath(link)
        if not os.path.isdir(run_dir) or made_at(run_dir) < since - 2:
            prev_t, prev_cpu, prev_procs, prev_net = now_t, cpu, procs, net
            continue                                 # the new run folder is not there yet
        if run_dir != current:
            current = run_dir
            print(f'resource_logger: logging into {run_dir}', flush=True)
        stamp = time.time()
        row = {'unix': f'{stamp:.1f}', 'time': time.strftime('%H:%M:%S', time.localtime(stamp))}
        busy_all = total_all = 0
        for core in sorted(cpu, key=lambda c: int(c[3:])):
            if core in prev_cpu:
                busy, total = cpu[core][0] - prev_cpu[core][0], cpu[core][1] - prev_cpu[core][1]
                row[f'{core}_pct'] = f'{100.0 * busy / max(1, total):.0f}'
                busy_all, total_all = busy_all + busy, total_all + total
        row['cpu_all_pct'] = f'{100.0 * busy_all / max(1, total_all):.0f}'
        row['load1'] = read('/proc/loadavg').split()[0]
        mean_mhz, min_mhz = cpu_mhz()
        row['cpu_mhz_mean'], row['cpu_mhz_min'] = f'{mean_mhz:.0f}', f'{min_mhz:.0f}'
        m = meminfo()
        row['ram_used_mb'] = f"{m['MemTotal'] - m['MemAvailable']:.0f}"
        row['ram_avail_mb'] = f"{m['MemAvailable']:.0f}"
        row['swap_used_mb'] = f"{m['SwapTotal'] - m['SwapFree']:.0f}"
        row['gpu_pct'] = f'{gpu_pct():.0f}'
        for zone, t in temperatures().items():
            row[f'temp_{zone}_c'] = f'{t:.1f}'
        for rail, mw in power_mw().items():
            row[f'power_{rail}_mw'] = f'{mw:.0f}'
        for iface, (rx, tx) in net.items():
            if iface in prev_net and (iface.startswith(('en', 'eth', 'wl'))):
                row[f'net_{iface}_rx_mbps'] = f'{8 * (rx - prev_net[iface][0]) / dt / 1e6:.1f}'
                row[f'net_{iface}_tx_mbps'] = f'{8 * (tx - prev_net[iface][1]) / dt / 1e6:.1f}'
        row['disk_free_gb'] = f'{shutil.disk_usage(run_dir).free / 2 ** 30:.1f}'
        row['bag_mb'] = f"{dir_mb(os.path.join(run_dir, 'bag')):.0f}"
        rss_total = 0.0
        proc_rows = []
        for pid, (name, group, jiffies, rss_mb, cores) in procs.items():
            rss_total += rss_mb
            old = prev_procs.get(pid)
            cpu_pct = 100.0 * (jiffies - old[2]) / HZ / dt if old and old[0] == name else 0.0
            if cpu_pct >= MIN_CPU or rss_mb >= MIN_RSS_MB:
                proc_rows.append([row['unix'], row['time'], pid, name, group, f'{cpu_pct:.1f}',
                                  f'{rss_mb:.0f}', cores])
        row['procs_rss_total_mb'] = f'{rss_total:.0f}'

        sys_path = os.path.join(run_dir, 'resources.csv')
        new = not os.path.exists(sys_path)
        fields = list(row)
        if not new:                                  # keep the columns of the existing header
            with open(sys_path) as f:
                fields = next(csv.reader(f), fields)
        with open(sys_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', restval='')
            if new:
                w.writeheader()
            w.writerow(row)
        proc_path = os.path.join(run_dir, 'processes.csv')
        new = not os.path.exists(proc_path)
        with open(proc_path, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['unix', 'time', 'pid', 'name', 'group', 'cpu_pct', 'rss_mb', 'cores'])
            w.writerows(proc_rows)
        prev_t, prev_cpu, prev_procs, prev_net = now_t, cpu, procs, net


# ---------------------------------------------------------------------------------------- summary
def pct(values, q):
    v = sorted(values)
    if not v:
        return float('nan')
    return v[min(len(v) - 1, int(math.ceil(q / 100.0 * len(v))) - 1)]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def summary(args):
    run_dir = os.path.realpath(args.run_dir)
    sys_path, proc_path = os.path.join(run_dir, 'resources.csv'), os.path.join(run_dir, 'processes.csv')
    if not os.path.exists(sys_path):
        raise SystemExit(f'no resources.csv in {run_dir} (was resource_logger running?)')
    rows = list(csv.DictReader(open(sys_path)))
    span = num(rows[-1]['unix']) - num(rows[0]['unix'])
    print(f'{run_dir}\n{len(rows)} samples over {span / 60:.1f} min ({rows[0]["time"]} - {rows[-1]["time"]})\n')

    def col(name):
        return [v for v in (num(r.get(name)) for r in rows) if not math.isnan(v)]

    def line(label, name, unit, fmt='{:.0f}'):
        v = col(name)
        if v:
            print(f'  {label:28s} mean {fmt.format(sum(v) / len(v)):>7} {unit:5s} p95 {fmt.format(pct(v, 95)):>7}'
                  f'   max {fmt.format(max(v)):>7}   min {fmt.format(min(v)):>7}')

    print('System')
    cores = sorted((k for k in rows[0] if k.startswith('cpu') and k[3].isdigit()), key=lambda k: int(k[3:-4]))
    for k in cores:
        line(f'core {k[3:-4]}', k, '%')
    line('all cores', 'cpu_all_pct', '%')
    line('load average (1 min)', 'load1', '', '{:.1f}')
    line('CPU clock (mean of cores)', 'cpu_mhz_mean', 'MHz')
    line('CPU clock (slowest core)', 'cpu_mhz_min', 'MHz')
    line('RAM used', 'ram_used_mb', 'MB')
    line('RAM available', 'ram_avail_mb', 'MB')
    line('swap used', 'swap_used_mb', 'MB')
    line('GPU load', 'gpu_pct', '%')
    for k in rows[0]:
        if k.startswith('temp_'):
            line(f'temperature {k[5:-2]}', k, 'C', '{:.1f}')
        elif k.startswith('power_'):
            line(f'power {k[6:-3]}', k, 'mW')
        elif k.startswith('net_'):
            line(k[4:-5].replace('_', ' '), k, 'Mb/s', '{:.1f}')
    line('disk free', 'disk_free_gb', 'GB', '{:.1f}')
    line('bag size', 'bag_mb', 'MB')

    if not os.path.exists(proc_path):
        return
    samples = {}
    for r in csv.DictReader(open(proc_path)):
        samples.setdefault(r['unix'], []).append(r)
    n = len(samples)
    per = {}
    for unix, procs in samples.items():
        for r in procs:
            key = (r['name'], r['group'])
            d = per.setdefault(key, {'cpu': [], 'rss': [], 'cores': set(), 'seen': set()})
            d['seen'].add(unix)
            d['cpu'].append(num(r['cpu_pct']))
            d['rss'].append(num(r['rss_mb']))
            d['cores'].add(r['cores'])
    # several processes can share a name (e.g. python3 helpers): add them up per sample
    by_sample = {}
    for unix, procs in samples.items():
        for r in procs:
            k = (r['name'], r['group'])
            c, m = by_sample.setdefault((k, unix), [0.0, 0.0])
            by_sample[(k, unix)] = [c + num(r['cpu_pct']), m + num(r['rss_mb'])]
    table = []
    for key in per:
        cpu = [by_sample[(key, u)][0] for u in samples if (key, u) in by_sample]
        rss = [by_sample[(key, u)][1] for u in samples if (key, u) in by_sample]
        mean_cpu = sum(cpu) / n                      # absent from a sample = idle there
        table.append((mean_cpu, pct(cpu, 95), max(rss), key, ','.join(sorted(per[key]['cores']))))
    table.sort(reverse=True)
    print(f'\nProcesses (CPU in % of ONE core: 100 = a whole core, the Jetson has {len(cores)}; '
          f'busiest {args.top} by mean)')
    print(f'  {"name":34s} {"group":9s} {"mean":>6} {"p95":>6} {"max RSS MB":>11}  cores')
    for mean_cpu, p95, rss, (name, group), cs in table[:args.top]:
        print(f'  {name[:34]:34s} {group:9s} {mean_cpu:6.1f} {p95:6.1f} {rss:11.0f}  {cs}')

    print('\nGroups (sum over their processes)')
    groups = {}
    for unix, procs in samples.items():
        for r in procs:
            g = groups.setdefault(r['group'], {}).setdefault(unix, [0.0, 0.0])
            g[0] += num(r['cpu_pct'])
            g[1] += num(r['rss_mb'])
    for g, per_unix in sorted(groups.items(), key=lambda kv: -sum(v[0] for v in kv[1].values())):
        cpu = [v[0] for v in per_unix.values()]
        rss = [v[1] for v in per_unix.values()]
        print(f'  {g:10s} CPU mean {sum(cpu) / n:6.1f} % of a core (p95 {pct(cpu, 95):6.1f})   '
              f'memory mean {sum(rss) / len(rss):6.0f} MB (max {max(rss):6.0f})')
    used, procs_rss = col('ram_used_mb'), col('procs_rss_total_mb')
    if used and procs_rss:
        other = [u - p for u, p in zip(used, procs_rss)]
        print(f'  other (GPU buffers, kernel, shared counted once): mean {sum(other) / len(other):.0f} MB '
              '(RAM used minus the processes\' resident memory; can be negative when processes share memory)')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('log', help='log every --interval s into the run folder the link points at')
    a.add_argument('link')
    a.add_argument('--interval', type=float, default=5.0)
    a.add_argument('--since', type=float, default=0.0, help='skip run folders made before this unix time')
    s = sub.add_parser('summary', help='summarise a logged run')
    here = os.path.dirname(os.path.abspath(__file__))
    s.add_argument('run_dir', nargs='?', default=os.path.join(here, '..', '..', 'slam', 'runs', 'latest'))
    s.add_argument('--top', type=int, default=30)
    args = ap.parse_args()
    try:
        (log if args.cmd == 'log' else summary)(args)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    sys.exit(main())
