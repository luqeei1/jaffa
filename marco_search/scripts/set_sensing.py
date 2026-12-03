"""Test helper: set /marco/search/sensing like search_manager does, and make sure it arrives.

    python3 set_sensing.py true|false     (waits until belief_node and person_node are connected)
"""
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

rclpy.init()
node = rclpy.create_node("set_sensing")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
pub = node.create_publisher(Bool, "/marco/search/sensing", latched)
want = {"belief_node", "person_node"}
def connected():
    return {i.node_name for i in node.get_subscriptions_info_by_topic("/marco/search/sensing")}
end = time.time() + 15.0
while not want <= connected() and time.time() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
if not want <= connected():
    print(f"set_sensing: still waiting for {sorted(want - connected())} after 15 s")
pub.publish(Bool(data=sys.argv[1].lower() == "true"))
end = time.time() + 1.5                     # stay up so reliable delivery completes
while time.time() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
node.destroy_node()
rclpy.shutdown()
