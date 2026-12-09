#!/usr/bin/env python3
"""
radar_publisher - the HLK-LD2450 mmWave radar as a ROS 2 node (presence only).

What it does
    Reads the LD2450 over serial (or makes up dummy data) and publishes, for each of the
    sensor's three target slots:
        radar/target<N>/x_pos_m   std_msgs/Float32   x position in metres (sideways, + = right)
        radar/target<N>/y_pos_m   std_msgs/Float32   y position in metres (straight out from sensor)
    where N is 1, 2 or 3, and for the belief map (marco_search belief_node):
        /radar/targets            geometry_msgs/PoseArray  every target in this frame, in frame_id
                                  (radar_link: x straight out from the sensor, y left, z up),
                                  stamped with the frame's arrival time. Published every tick with
                                  fresh data, EMPTY when nobody is seen (that is evidence too).

Behaviour when targets come and go
    - Only slots with a target are published. Empty slots stay silent.
    - When a target leaves, its x and y topics publish NaN once, then stop.
    - Slot numbers are the sensor's own slot order, not a persistent identity.
    - /radar/targets is published whenever a fresh frame exists, with or without targets.

Run it (after "colcon build" and "source install/setup.bash")
    ros2 launch radar_publisher radar_publisher.launch.py
    ros2 launch radar_publisher radar_publisher.launch.py use_dummy:=true
    ros2 run radar_publisher radar_publisher --ros-args -p use_dummy:=true

Parameters
    use_dummy        true = no sensor, publish a made-up signal (default false)
    port             serial port of the sensor (default /dev/serial/by-id/usb-FTDI_TTL232RG-VIP_FTU7BYWY-if00-port0, the FTDI cable)
    baudrate         serial speed (default 256000, 8N1)
    publish_rate_hz  how often to publish the newest reading (default 10.0)
    stale_timeout_s  stop publishing if no frame has arrived for this long (default 1.0)
    frame_id         TF frame of /radar/targets (default radar_link; the launch file of
                     marco_search publishes base_link -> radar_link)
    flip_x           true if the sensor is mounted upside down (mirrors left/right) (default false)
    silent_warn_s    warn when the open port has delivered no frame for this long (default 5.0).
                     9 Dec: the port opened fine every run but the LD2450 sent nothing all evening,
                     and nothing said so (the publisher stayed silent and the belief map got no radar).
"""
import math
import threading
import time

import rclpy
import serial
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray
from rclpy.duration import Duration
from std_msgs.msg import Float32

HEADER = bytes([0xAA, 0xFF, 0x03, 0x00])
TRAILER = bytes([0x55, 0xCC])
FRAME_LEN = 30
N_SLOTS = 3


# ---------------------------------------------------------------- framing and decoding

def split_frames(buf):
    """Pull complete frames out of buf. Returns (frames, leftover bytes, junk count, bad count)."""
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
    """Bit 15 set = positive, clear = negative, low 15 bits = magnitude."""
    mag = raw & 0x7FFF
    return mag if raw & 0x8000 else -mag


def decode(frame):
    """Return a list of N_SLOTS dicts with 'active', 'x_m' and 'y_m'. Speed is ignored."""
    slots = []
    for k in range(N_SLOTS):
        o = 4 + 8 * k
        xr = frame[o] | frame[o + 1] << 8
        yr = frame[o + 2] | frame[o + 3] << 8
        slots.append({
            'active': bool((xr & 0x7FFF) or (yr & 0x7FFF)),
            'x_m': sign_mag(xr) / 1000.0,
            'y_m': sign_mag(yr) / 1000.0,
        })
    return slots


# ---------------------------------------------------------------- sensor reader

class LD2450Reader(threading.Thread):
    """Reads frames in the background and keeps only the newest one."""

    def __init__(self, port, baudrate):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baudrate, timeout=0.1)
        self.lock = threading.Lock()
        self.latest = None  # (monotonic time, list of slot dicts)
        self.stop_event = threading.Event()
        self.error = None

    def run(self):
        buf = bytearray()
        try:
            self.ser.reset_input_buffer()
            while not self.stop_event.is_set():
                chunk = self.ser.read(256)
                if not chunk:
                    continue
                buf += chunk
                frames, buf, _, _ = split_frames(buf)
                for f in frames:
                    with self.lock:
                        self.latest = (time.monotonic(), decode(f))
        except serial.SerialException as e:  # e.g. USB cable unplugged
            self.error = str(e)
        finally:
            self.ser.close()

    def newest(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.stop_event.set()
        self.join(timeout=1.0)


# ---------------------------------------------------------------- dummy data

_NO_TARGET = {'active': False, 'x_m': 0.0, 'y_m': 0.0}


def _target(x, y):
    return {'active': True, 'x_m': x, 'y_m': y}


def dummy_slots(t):
    """Made-up presence over a 30 s loop: slot 1 is present and swaying, slot 2 joins for 10 s."""
    phase = t % 30.0
    slots = [dict(_NO_TARGET) for _ in range(N_SLOTS)]
    if phase < 25.0:
        slots[0] = _target(0.4 * math.sin(t / 4.0), 2.0 + 0.5 * math.cos(t / 3.0))
    if 10.0 <= phase < 20.0:
        slots[1] = _target(-1.2, 3.5)
    return slots


# ---------------------------------------------------------------- node

class RadarPublisher(Node):

    def __init__(self):
        super().__init__('radar_publisher')
        self.declare_parameter('use_dummy', False)
        self.declare_parameter('port', '/dev/serial/by-id/usb-FTDI_TTL232RG-VIP_FTU7BYWY-if00-port0')
        self.declare_parameter('baudrate', 256000)
        self.declare_parameter('publish_rate_hz', 10.0)
        self.declare_parameter('stale_timeout_s', 1.0)
        self.declare_parameter('frame_id', 'radar_link')
        self.declare_parameter('flip_x', False)
        self.declare_parameter('silent_warn_s', 5.0)

        self.use_dummy = self.get_parameter('use_dummy').value
        port = self.get_parameter('port').value
        baudrate = self.get_parameter('baudrate').value
        rate = self.get_parameter('publish_rate_hz').value
        self.stale_timeout = self.get_parameter('stale_timeout_s').value
        self.frame_id = self.get_parameter('frame_id').value
        self.flip_x = self.get_parameter('flip_x').value
        self.silent_warn_s = self.get_parameter('silent_warn_s').value
        self._silent = False           # currently warning about no frames

        self.reader = None
        self._t0 = time.monotonic()
        self._error_logged = False
        if not self.use_dummy:
            try:
                self.reader = LD2450Reader(port, baudrate)
            except serial.SerialException as e:
                raise RuntimeError(f"can't open {port}: {e}. Is the FTDI cable plugged in, "
                                   f"and are you in the 'dialout' group?") from e
            self.reader.start()
            self.get_logger().info(f'LD2450 opened on {port} @ {baudrate}')
        else:
            self.get_logger().info('Running with DUMMY data (no sensor)')

        self.x_pubs, self.y_pubs = [], []
        for n in range(1, N_SLOTS + 1):
            self.x_pubs.append(self.create_publisher(Float32, f'radar/target{n}/x_pos_m', 10))
            self.y_pubs.append(self.create_publisher(Float32, f'radar/target{n}/y_pos_m', 10))
        self._was_active = [False] * N_SLOTS
        self.targets_pub = self.create_publisher(PoseArray, '/radar/targets', 10)

        self.timer = self.create_timer(1.0 / rate, self.on_timer)

    def _current_slots(self):
        """(age of the frame in s, slot data), or None if there is nothing fresh to publish."""
        if self.use_dummy:
            return 0.0, dummy_slots(time.monotonic() - self._t0)
        if self.reader.error:
            if not self._error_logged:
                self.get_logger().error(f'Serial error: {self.reader.error}')
                self._error_logged = True
            return None
        snap = self.reader.newest()
        age = time.monotonic() - snap[0] if snap is not None else math.inf
        self._check_silence(snap, age)
        if age > self.stale_timeout:
            return None  # don't publish stale or invented values
        return age, snap[1]

    def _check_silence(self, snap, age):
        silent_for = time.monotonic() - self._t0 if snap is None else age
        if silent_for > self.silent_warn_s:
            what = 'since the port was opened' if snap is None else 'since the last one'
            self.get_logger().warning(
                f'no frames from the LD2450 for {silent_for:.0f} s {what}: the sensor is not sending '
                '(is its battery charged? are its TX -> adapter RX and GND wires on?)',
                throttle_duration_sec=10.0)
            self._silent = True
        elif self._silent and age <= self.stale_timeout:
            self.get_logger().info('LD2450 frames arriving again')
            self._silent = False

    def on_timer(self):
        current = self._current_slots()
        if current is None:
            return
        age, slots = current
        self._publish_targets(age, slots)
        for i, s in enumerate(slots):
            if s['active']:
                self._publish(i, s['x_m'], s['y_m'])
            elif self._was_active[i]:
                self._publish(i, math.nan, math.nan)  # target has left: say so once
            self._was_active[i] = s['active']

    def _publish_targets(self, age, slots):
        """All active slots as poses in radar_link (ROS axes: x out of the sensor, y left).

        The LD2450's own x is sideways (+ = right, seen from behind the sensor) and its y is
        straight out, so ROS x = sensor y and ROS y = -sensor x (flip_x mirrors that).
        """
        msg = PoseArray()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = (self.get_clock().now() - Duration(seconds=age)).to_msg()
        for s in slots:
            if not s['active']:
                continue
            p = Pose()
            p.position.x = float(s['y_m'])
            p.position.y = float(s['x_m'] if self.flip_x else -s['x_m'])
            p.orientation.w = 1.0
            msg.poses.append(p)
        self.targets_pub.publish(msg)

    def _publish(self, i, x, y):
        mx = Float32()
        mx.data = float(x)
        self.x_pubs[i].publish(mx)
        my = Float32()
        my.data = float(y)
        self.y_pubs[i].publish(my)

    def close(self):
        """Cleanly close hardware resources before destroying the node."""
        if self.reader is not None:
            self.get_logger().info('Closing LD2450 serial port...')
            self.reader.stop()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RadarPublisher()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()