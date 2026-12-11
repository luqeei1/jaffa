#!/usr/bin/env python3
"""Jetson side of network teleop: UDP from remote_teleop.py -> /cmd_vel_teleop (+ /estop).

Runs next to p2os_driver on the robot. Listens for command packets from the
laptop, publishes them on /cmd_vel and replies with battery + odom speeds so
the laptop can show link health. /cmd_vel_teleop goes through cmd_vel_mux, which gives it
priority over Nav2.

E-stop: while the laptop holds its e-stop flag, /estop true is re-sent every second (so a
restarted mux picks it up again); clearing the flag on the laptop sends /estop false once.

Voice lines: voice_teleop.py also sends "say" packets carrying a clip name; they are published
on /marco/speech/say (std_msgs/String) for marco_audio's speech_node. While speech_node reports
/marco/speech/active true, the status reply carries the SPEAKING flag so the laptop can show it.

Safety: if active packets stop arriving for `timeout` s (Wi-Fi drop, laptop
crash), it publishes zero velocity for `idle_tail` s, then goes quiet. The
driver's own cmd_vel_timeout is a second backstop.

CPU: packets are read by a thread that blocks on the socket (wakes per packet, or every WATCHDOG_S for
the link-lost check). It used to poll from a 100 Hz rclpy timer, which cost ~17 % of a core with
nobody driving (8 Dec 18:44, on the cores Nav2 runs on).

  ros2 run p3at_real teleop_receiver.py --ros-args -p port:=9870
"""
import re
import socket
import struct
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from p2os_msgs.msg import BatteryState  # p2os type, not sensor_msgs: one type per topic
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

# Wire format, shared with remote_teleop.py (network byte order).
CMD_FMT = '!4sIIBff'
CMD_MAGIC = b'P3TC'
CMD_ACTIVE = 0x1   # command flags byte (older laptops send 0/1, i.e. never e-stop)
CMD_ESTOP = 0x2
STATUS_FMT = '!4sIffffB'
STATUS_MAGIC = b'P3TS'
MUX_FLAGS = {'estop': 0x1, 'nav': 0x2, 'nav_blocked': 0x4}  # status flags byte <- mux state
SPEAKING = 0x8     # status flags byte: speech_node is playing a clip
ESTOP_REPEAT_S = 1.0
# say packet (voice_teleop.py): magic, session, say id (sent up to 3 times, same id), clip name
SAY_FMT = '!4sII32s'
SAY_MAGIC = b'P3SY'
CLIP_NAME = re.compile(r'[a-z0-9_\-]{1,32}')
# speech_node repeats /marco/speech/active every 0.5 s; older than this = speech_node gone
SPEAKING_STALE_S = 1.5
WATCHDOG_S = 0.05  # socket wait: the link-lost check (and its 20 Hz brake) runs at least this often


def clamp(x, limit):
    return max(-limit, min(limit, x))


class TeleopReceiver(Node):

    def __init__(self):
        super().__init__('teleop_receiver')
        port = self.declare_parameter('port', 9870).value
        self.timeout = self.declare_parameter('timeout', 0.3).value
        self.idle_tail = self.declare_parameter('idle_tail', 0.5).value
        self.max_v = self.declare_parameter('max_linear', 0.5).value
        self.max_w = self.declare_parameter('max_angular', 1.0).value
        say_topic = self.declare_parameter('say_topic', '/marco/speech/say').value
        active_topic = self.declare_parameter('speech_active_topic', '/marco/speech/active').value

        self.pub = self.create_publisher(Twist, 'cmd_vel_teleop', 10)
        self.estop_pub = self.create_publisher(Bool, 'estop', 10)
        self.laptop_estop = False
        self.estop_sent = 0.0
        self.mux = ''
        self.create_subscription(
            String, 'cmd_vel_mux/active', self.on_mux,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, 'odom', self.on_odom, 10)
        self.create_subscription(BatteryState, 'battery_state', self.on_battery, 10)
        self.battery = float('nan')
        self.odom_v = 0.0
        self.odom_w = 0.0
        self.say_pub = self.create_publisher(String, say_topic, 10)
        self.create_subscription(Bool, active_topic, self.on_speech_active, 10)
        self.speaking = False
        self.speaking_at = 0.0
        self.say_session = None
        self.last_say_id = 0

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('0.0.0.0', port))
        self.sock.settimeout(WATCHDOG_S)

        self.session = None
        self.last_seq = 0
        self.peer = None
        self.last_active = None  # time of last active packet, None = not driving
        self.stopping_since = None

        self.running = True
        self.listener = threading.Thread(target=self.listen, name='teleop_udp', daemon=True)
        self.listener.start()
        self.get_logger().info(f'listening for remote_teleop on UDP :{port}')

    def stop(self):
        self.running = False
        self.listener.join(timeout=1.0)

    def on_odom(self, msg):
        self.odom_v = msg.twist.twist.linear.x
        self.odom_w = msg.twist.twist.angular.z

    def on_battery(self, msg):
        self.battery = msg.voltage

    def on_mux(self, msg):
        self.mux = msg.data

    def on_speech_active(self, msg):
        self.speaking = msg.data
        self.speaking_at = time.monotonic()

    def handle_say(self, data, addr):
        """A voice line from voice_teleop.py -> /marco/speech/say (each say id published once)."""
        if len(data) != struct.calcsize(SAY_FMT):
            return
        _magic, session, say_id, raw = struct.unpack(SAY_FMT, data)
        if session == self.say_session and say_id <= self.last_say_id:
            return  # repeat of one already published
        self.say_session = session
        self.last_say_id = say_id
        name = raw.rstrip(b'\0').decode('ascii', errors='replace')
        if not CLIP_NAME.fullmatch(name):
            self.get_logger().warn(f'bad clip name from {addr[0]}: {name!r}')
            return
        self.get_logger().info(f'say "{name}" (from {addr[0]})')
        self.say_pub.publish(String(data=name))

    def handle_estop(self, estop, now):
        if estop and (not self.laptop_estop or now - self.estop_sent >= ESTOP_REPEAT_S):
            if not self.laptop_estop:
                self.get_logger().warn('E-STOP from remote teleop')
            self.estop_pub.publish(Bool(data=True))
            self.estop_sent = now
        elif not estop and self.laptop_estop:
            self.get_logger().info('e-stop released from remote teleop')
            self.estop_pub.publish(Bool(data=False))
        self.laptop_estop = estop

    def listen(self):
        """Socket thread: handle each packet as it arrives, and run the watchdog between packets."""
        while self.running:
            try:
                data, addr = self.sock.recvfrom(64)
            except socket.timeout:
                data = None
            except OSError:
                if not self.running:
                    break
                data = None
                time.sleep(WATCHDOG_S)
            try:
                now = time.monotonic()
                if data is not None:
                    self.on_packet(data, addr, now)
                self.watchdog(now)
            except Exception as e:  # never let one bad packet end teleop
                self.get_logger().error(f'teleop packet handling failed: {e!r}', throttle_duration_sec=5.0)

    def on_packet(self, data, addr, now):  # not `handle`: that is rclpy Node's own handle property
        if data[:4] == SAY_MAGIC:
            self.handle_say(data, addr)
            return
        pkt = self.parse(data, addr)
        if not pkt:
            return
        seq, flags, v, w = pkt
        active = flags & CMD_ACTIVE
        self.handle_estop(bool(flags & CMD_ESTOP), now)
        self.reply(seq, now)
        if active:
            self.publish(clamp(v, self.max_v), clamp(w, self.max_w))
            self.last_active = now
            self.stopping_since = None
        elif self.last_active is not None:
            self.last_active = None  # sender's own idle tail already sent zeros
            self.get_logger().info('teleop idle')

    def watchdog(self, now):
        """Active stream went silent -> brake, then release /cmd_vel."""
        if self.last_active is not None and now - self.last_active > self.timeout:
            if self.stopping_since is None:
                self.stopping_since = now
                self.last_brake = 0.0
                self.get_logger().warn('teleop link lost, stopping robot')
            if now - self.last_brake >= 0.9 * WATCHDOG_S:  # ~20 Hz (margin for socket wake jitter)
                self.publish(0.0, 0.0)
                self.last_brake = now
            if now - self.stopping_since > self.idle_tail:
                self.last_active = None
                self.stopping_since = None

    def parse(self, data, addr):
        if len(data) != struct.calcsize(CMD_FMT):
            return None
        magic, session, seq, active, v, w = struct.unpack(CMD_FMT, data)
        if magic != CMD_MAGIC:
            return None
        if session != self.session:  # new laptop run (or a second laptop)
            self.get_logger().info(f'teleop session from {addr[0]}:{addr[1]}')
            self.session = session
            self.last_seq = 0
            self.laptop_estop = False  # a new laptop run never releases an e-stop it did not set
        elif seq <= self.last_seq:
            return None  # late / duplicated datagram
        self.last_seq = seq
        self.peer = addr
        return seq, active, v, w

    def reply(self, seq, now):
        age = 0.0 if self.last_active is None else now - self.last_active
        flags = MUX_FLAGS.get(self.mux, 0)
        if self.speaking and now - self.speaking_at < SPEAKING_STALE_S:
            flags |= SPEAKING
        pkt = struct.pack(STATUS_FMT, STATUS_MAGIC, seq, self.battery,
                          self.odom_v, self.odom_w, age, flags)
        try:
            self.sock.sendto(pkt, self.peer)
        except OSError:
            pass

    def publish(self, v, w):
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = w
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = TeleopReceiver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.stop()
    if rclpy.ok():  # under ros2 launch, Ctrl-C has already shut ROS down (and p2os stops the robot)
        node.publish(0.0, 0.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
