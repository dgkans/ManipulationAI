"""ROS 2 policy node (system Python): checks observation freshness, asks the ML process, publishes ActionChunk."""
import sys

import rclpy
from builtin_interfaces.msg import Time
from manipai_msgs.msg import ActionChunk
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState

import wire
from guard import OK, ObservationGuard

ns = lambda t: t.sec * 1_000_000_000 + t.nanosec


class PolicyNode(Node):
    def __init__(self, sock, prefix, period=0.1):
        super().__init__("manipai_policy")
        self.path, self.prefix, self.period = sock, prefix, period
        self.guard, self.state, self.now, self.seq, self.episode = ObservationGuard(), None, 0, 0, None
        self.link = None
        self.pub = self.create_publisher(ActionChunk, "/policy/action_chunk", 1)
        self.create_subscription(Clock, "/clock", self.on_clock, 10)
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 10)

    def on_clock(self, m):
        t = ns(m.clock)
        if t < self.now:  # simulation restarted: forget everything tied to the old clock
            self.guard.reset()
            self.get_logger().info("clock moved backwards, state cleared")
        self.now = t

    def on_state(self, m):
        self.state = m
        self.now = max(self.now, ns(m.header.stamp))

    def on_image(self, m):
        episode = int(m.header.frame_id.rsplit("/", 1)[1])
        if episode != self.episode:
            self.episode, self.seq = episode, 0
            self.guard.reset()
            self.now = ns(m.header.stamp)
        if self.state is None:
            return
        why = self.guard.check(ns(m.header.stamp), ns(self.state.header.stamp), self.now)
        if why != OK:
            self.get_logger().warning(f"observation rejected: {why}")
            return
        try:
            if self.link is None:
                self.link = wire.connect(self.path, 2.0)
            wire.send(self.link, {"height": m.height, "width": m.width, "state": list(self.state.position)}, bytes(m.data))
            r, _ = wire.recv(self.link)
        except OSError as e:
            self.link = None
            self.get_logger().error(f"ML process unavailable: {e}")
            return
        c, stamp = ActionChunk(), ns(m.header.stamp)
        c.header.stamp, c.header.frame_id = m.header.stamp, "link0"
        c.episode, c.sequence, c.step_period, c.width, c.commands = episode, self.seq, self.period, 8, r["commands"]
        end = stamp + int(self.prefix * self.period * 1e9)
        c.expiry = Time(sec=end // 1_000_000_000, nanosec=end % 1_000_000_000)
        self.seq += 1
        self.pub.publish(c)


rclpy.init()
node = PolicyNode(sys.argv[1], int(sys.argv[2]))
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
