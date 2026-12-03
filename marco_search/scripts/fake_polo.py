"""Publish one SoundEvent that looks like a child answering Polo from 45 deg left, 0.8 confidence."""
import math, sys, time
import rclpy
from marco_audio_msgs.msg import SoundEvent
rclpy.init(); n = rclpy.create_node("fake_polo")
pub = n.create_publisher(SoundEvent, "/marco/audio/sound_event", 10)
deg = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
end = time.time() + 15.0
while "belief_node" not in {i.node_name for i in n.get_subscriptions_info_by_topic("/marco/audio/sound_event")} \
        and time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.1)
m = SoundEvent(); m.header.stamp = n.get_clock().now().to_msg(); m.header.frame_id = "mic_array_link"
m.azimuth = math.radians(deg); m.azimuth_std = math.radians(10); m.confidence = 0.8
m.level_db = -40.0; m.method = "gcc_phat"; m.type = "keyword"; m.keyword = "polo"
pub.publish(m)
end = time.time() + 1.5
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.1)
print("fake Polo sent at", deg, "deg")
n.destroy_node(); rclpy.shutdown()
