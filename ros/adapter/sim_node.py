"""ROS 2 robot-side node (system Python). Publishes camera, joints and clock, checks chunks and drives the simulator.

Lockstep: simulated time waits for a chunk, up to a wall-clock limit. With no usable chunk the last command is held,
and after `max_holds` held steps the episode is aborted. This is not real-time execution.
"""
import json
import sys
import time

import rclpy
from builtin_interfaces.msg import Time
from manipai_msgs.msg import ActionChunk
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState

import wire
from guard import OK, ChunkGuard

NAMES = [f"panda_joint{i}" for i in range(1, 8)] + ["gripper_opening"]
ns = lambda t: t.sec * 1_000_000_000 + t.nanosec


class SimNode(Node):
    def __init__(self, sock, wait_s=1.0, max_holds=5):
        super().__init__("manipai_sim")
        self.link = wire.connect(sock, 30.0)
        self.wait, self.max_holds, self.inbox = wait_s, max_holds, []
        self.img = self.create_publisher(Image, "/camera/image_raw", 10)
        self.js = self.create_publisher(JointState, "/joint_states", 10)
        self.clk = self.create_publisher(Clock, "/clock", 10)
        self.create_subscription(ActionChunk, "/policy/action_chunk", self.inbox.append, 10)

    def call(self, **head):
        wire.send(self.link, head)
        return wire.recv(self.link)

    def publish(self, r, image, episode):
        t = round(r["t"] * 100_000_000)
        stamp = Time(sec=t // 1_000_000_000, nanosec=t % 1_000_000_000)
        self.clk.publish(Clock(clock=stamp))
        j = JointState(name=NAMES, position=r["state"])
        j.header.stamp = stamp
        self.js.publish(j)
        m = Image(height=r["height"], width=r["width"], encoding="rgb8", step=r["width"] * 3)
        m.header.stamp, m.header.frame_id = stamp, f"fixed_camera/{episode}"
        m.data = image
        self.img.publish(m)
        return t

    def run(self, name, episode, on_step=None):
        """on_step(node, t) lets the fault tests act between steps. Returns the result with latency and rejections."""
        r, image = self.call(op="reset", episode=name)
        guard = ChunkGuard(r["low"], r["high"])
        guard.reset(episode)
        self.inbox.clear()
        plan, out = [], {"episode": name, "round_trip_s": [], "rejected": {}, "holds": 0, "cube": [], "aborted": None}
        holds = 0
        while not r["done"]:
            if on_step:
                on_step(self, r["t"])
            if not plan:
                t0 = time.perf_counter()
                now = self.publish(r, image, episode)
                while not plan and time.perf_counter() - t0 < self.wait:
                    rclpy.spin_once(self, timeout_sec=0.02)
                    while self.inbox and not plan:
                        c = self.inbox.pop(0)
                        why = guard.check(c.episode, c.sequence, ns(c.header.stamp), ns(c.expiry), now, c.width, list(c.commands))
                        if why == OK:
                            u = list(c.commands)
                            plan = [u[i:i + c.width] for i in range(0, len(u), c.width)]
                            out["round_trip_s"].append(time.perf_counter() - t0)
                        else:
                            out["rejected"][why] = out["rejected"].get(why, 0) + 1
            if plan:
                a, holds = plan.pop(0), 0
            else:
                a, holds = r["cmd"], holds + 1
                out["holds"] += 1
                if holds > self.max_holds:
                    out["aborted"] = "no valid action chunk"
                    break
            r, image = self.call(op="step", action=a)
            out["cube"].append(r["cube"])
        return {**out, **{k: r["summary"][k] for k in ("success", "outcome", "steps", "events")}}

    def wait_for_policy(self, seconds=20.0):
        t = time.time()
        while time.time() - t < seconds:
            if self.count_subscribers("/camera/image_raw") and self.count_publishers("/policy/action_chunk"):
                time.sleep(0.3)
                return
            rclpy.spin_once(self, timeout_sec=0.05)
        raise RuntimeError("policy node not found")


if __name__ == "__main__":
    rclpy.init()
    node = SimNode(sys.argv[1])
    node.wait_for_policy()
    res = [node.run(e, i + 1) for i, e in enumerate(sys.argv[3:])]
    with open(sys.argv[2], "x") as f:
        json.dump(res, f)
