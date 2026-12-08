#!/usr/bin/env python3
"""Do the sensors agree on where people are? Live check of what the belief map is fed (8 Dec).

Run by fusion_check.sh (which starts the sensors with a fake, still robot pose). Turns sensing on,
collects for --seconds, then prints, per sensor, every person it saw as (x forward, y left) in
base_link, and how far apart the camera, thermal and radar put the same person.

  camera   /marco/person/detections   RealSense + YOLO, in the colour optical frame
  thermal  /marco/thermal/detections  OAK Thermal YOLO, distance from the RealSense depth
  radar    /radar/targets             LD2450, in radar_link

Stand (or have someone stand) 1-3 m in front of the robot, a little to one side, and keep moving a
little so the radar keeps you. Same person, same place: the three should agree to ~0.3 m, and all
should put you on the same side (y > 0 = the robot's left).
"""
import argparse
import math
import statistics
import time

import rclpy
from geometry_msgs.msg import PoseArray
from marco_search_msgs.msg import PersonDetections
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


def apply(tr, x, y, z):
    """Transform point (x, y, z) with a geometry_msgs Transform."""
    q, t = tr.rotation, tr.translation
    # v' = q v q* + t
    tx = 2.0 * (q.y * z - q.z * y)
    ty = 2.0 * (q.z * x - q.x * z)
    tz = 2.0 * (q.x * y - q.y * x)
    return (x + q.w * tx + (q.y * tz - q.z * ty) + t.x,
            y + q.w * ty + (q.z * tx - q.x * tz) + t.y,
            z + q.w * tz + (q.x * ty - q.y * tx) + t.z)


class FusionCheck(Node):
    def __init__(self, base):
        super().__init__('fusion_check')
        self.base = base
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.points = {'camera': [], 'thermal': [], 'radar': []}   # (t, x, y)
        self.frames = {'camera': 0, 'thermal': 0, 'radar': 0}
        self.errors = set()
        self.sensing = self.create_publisher(Bool, '/marco/search/sensing', LATCHED)
        self.create_subscription(PersonDetections, '/marco/person/detections',
                                 lambda m: self.on_dets('camera', m), 10)
        self.create_subscription(PersonDetections, '/marco/thermal/detections',
                                 lambda m: self.on_dets('thermal', m), 10)
        self.create_subscription(PoseArray, '/radar/targets', self.on_radar, 10)

    def to_base(self, frame, x, y, z):
        try:
            tr = self.tf.lookup_transform(self.base, frame, Time()).transform
        except Exception as e:  # noqa: BLE001
            self.errors.add(f'no TF {frame} -> {self.base}: {type(e).__name__}')
            return None
        return apply(tr, x, y, z)

    def on_dets(self, name, msg):
        self.frames[name] += 1
        for d in msg.detections:
            p = self.to_base(msg.header.frame_id, d.position.x, d.position.y, d.position.z)
            if p is not None:
                self.points[name].append((time.monotonic(), p[0], p[1]))

    def on_radar(self, msg):
        self.frames['radar'] += 1
        for pose in msg.poses:
            p = self.to_base(msg.header.frame_id, pose.position.x, pose.position.y, pose.position.z)
            if p is not None:
                self.points['radar'].append((time.monotonic(), p[0], p[1]))


def clusters(pts, radius=0.6):
    """Group (x, y) points into people: greedy, around the running median. Returns [(x, y, n)]."""
    groups = []
    for _, x, y in pts:
        for g in groups:
            if math.hypot(x - g['x'], y - g['y']) < radius:
                g['pts'].append((x, y))
                g['x'] = statistics.median(p[0] for p in g['pts'])
                g['y'] = statistics.median(p[1] for p in g['pts'])
                break
        else:
            groups.append({'x': x, 'y': y, 'pts': [(x, y)]})
    return sorted(((g['x'], g['y'], len(g['pts'])) for g in groups), key=lambda c: -c[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--base', default='base_link')
    ap.add_argument('--min-share', type=float, default=0.2,
                    help='a person must be in this share of a sensor\'s frames to be reported')
    args, _ = ap.parse_known_args()

    rclpy.init()
    node = FusionCheck(args.base)
    node.sensing.publish(Bool(data=True))
    print(f'sensing ON: collecting {args.seconds:.0f} s ...', flush=True)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.sensing.publish(Bool(data=False))
    for _ in range(5):
        rclpy.spin_once(node, timeout_sec=0.1)

    print('\nper sensor (x forward, y left of the robot, metres):')
    people = {}
    for name, pts in node.points.items():
        n_frames = node.frames[name]
        found = [c for c in clusters(pts) if n_frames and c[2] >= args.min_share * n_frames]
        people[name] = found
        if not n_frames:
            print(f'  {name:8s} NO MESSAGES (is it running?)')
        elif not found:
            print(f'  {name:8s} {n_frames} frames, nobody seen')
        else:
            desc = ', '.join(f'({x:+.2f}, {y:+.2f}) in {min(1.0, n / n_frames):.0%} of frames'
                             for x, y, n in found)
            print(f'  {name:8s} {n_frames} frames: {desc}')
    for e in sorted(node.errors):
        print(f'  !! {e}')

    # Each person the camera saw, matched with the nearest thermal / radar person (within 1.5 m).
    # Bearings are from each sensor's own position, so a turned mount shows up as a steady offset.
    origin = {name: node.to_base(frame, 0.0, 0.0, 0.0) for name, frame in
              (('camera', 'camera_color_optical_frame'), ('thermal', 'camera_color_optical_frame'),
               ('radar', 'radar_link'))}

    def bearing(name, x, y):
        o = origin.get(name) or (0.0, 0.0, 0.0)
        return math.degrees(math.atan2(y - o[1], x - o[0]))

    print('\nagreement per person (matched to the camera; bearing from each sensor\'s own position):')
    anchors = people['camera'] or people['radar'] or people['thermal']
    worst, offsets = 0.0, {'thermal': [], 'radar': []}
    for ax, ay, _ in anchors:
        row = [f'  person at ({ax:+.2f}, {ay:+.2f}):']
        for name in ('camera', 'thermal', 'radar'):
            near = min(people[name], key=lambda c: math.hypot(c[0] - ax, c[1] - ay), default=None)
            if near is None or math.hypot(near[0] - ax, near[1] - ay) > 1.5:
                row.append(f'{name} -')
                continue
            d = math.hypot(near[0] - ax, near[1] - ay)
            worst = max(worst, d)
            b = bearing(name, near[0], near[1])
            row.append(f'{name} {d:.2f} m off, bearing {b:+.1f} deg')
            if name != 'camera' and people['camera']:
                offsets[name].append(b - bearing('camera', ax, ay))
        print(' | '.join(row))
    for name, offs in offsets.items():
        if offs:
            print(f'  {name} bearing - camera bearing: ' + ', '.join(f'{o:+.1f}' for o in offs) + ' deg')
    if sum(1 for n in people if people[n]) >= 2:
        print('  OK: within 0.5 m' if worst <= 0.5 else
              '  !! more than 0.5 m apart: check the mounting TFs (run_demo.sh CAM_*/RADAR_*) or calibration')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
