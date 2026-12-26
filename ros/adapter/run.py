"""Start the ML, simulation and policy processes, then run nominal episodes and faults through ROS 2 topics.

usage: run.py CHECKPOINT PREFIX OUT.json BAG_DIR EPISODE [EPISODE ...]
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Time
from manipai_msgs.msg import ActionChunk

from sim_node import SimNode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENV = str(ROOT / ".venv/bin/python")
ckpt, prefix, out, bag, episodes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
if Path(out).exists() or Path(bag).exists():
    sys.exit("output exists; choose new names")
tmp = tempfile.mkdtemp(prefix="manipai_ros_")
ml_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH", "AMENT_PREFIX_PATH")}
procs = {}


def start_ml(path):
    if os.path.exists(path):
        os.unlink(path)
    p = subprocess.Popen([VENV, str(HERE / "ml_server.py"), path, ckpt, prefix], env=ml_env, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    procs["ml"] = p
    return p


def ready(p):
    if p.stdout.readline().strip() != "ready":
        raise RuntimeError("process failed to start")


def fault_chunk(node, episode, seq, t_ns, expiry_ns, value=0.0):
    c = ActionChunk(episode=episode, sequence=seq, step_period=0.1, width=8, commands=[value] * 8)
    c.header.stamp = Time(sec=t_ns // 10**9, nanosec=t_ns % 10**9)
    c.expiry = Time(sec=expiry_ns // 10**9, nanosec=expiry_ns % 10**9)
    node.fault_pub.publish(c)


try:
    ml = start_ml(f"{tmp}/ml.sock")
    sim = procs["sim"] = subprocess.Popen([VENV, str(HERE / "sim_server.py"), f"{tmp}/sim.sock"], env=ml_env, cwd=ROOT,
                                          stdout=subprocess.PIPE, text=True)
    ready(ml), ready(sim)
    procs["policy"] = subprocess.Popen([sys.executable, str(HERE / "policy_node.py"), f"{tmp}/ml.sock", prefix])
    rclpy.init()
    node = SimNode(f"{tmp}/sim.sock")
    node.fault_pub = node.create_publisher(ActionChunk, "/policy/action_chunk", 10)
    node.wait_for_policy()
    res = {"nominal": [], "faults": {}}
    n = 0

    procs["bag"] = subprocess.Popen(["ros2", "bag", "record", "-o", bag, "/camera/image_raw", "/joint_states", "/clock",
                                     "/policy/action_chunk"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = time.time()
    while node.count_subscribers("/clock") < 2 and time.time() - t < 15:
        rclpy.spin_once(node, timeout_sec=0.1)
    time.sleep(0.5)
    for e in episodes:
        n += 1
        res["nominal"].append(node.run(e, n))
        if n == 1:
            procs["bag"].send_signal(2)
            procs["bag"].wait(20)
    # A simulator reset moves the clock back to zero, so every episode after the first also exercises clock reset.

    e = episodes[0]

    def old_messages(nd, t):  # duplicate sequence, previous episode, expired, unsafe: none may move the arm
        if t == int(prefix):
            now = t * 100_000_000
            fault_chunk(nd, n, 0, now, now + 10**9)
            fault_chunk(nd, n - 1, 99, now, now + 10**9)
            fault_chunk(nd, n, 50, now - 10**9, now)
            fault_chunk(nd, n, 51, now, now + 10**9, value=99.0)
            time.sleep(0.05)
            for _ in range(8):
                rclpy.spin_once(nd, timeout_sec=0.01)
    n += 1
    res["faults"]["bad_chunks"] = node.run(e, n, old_messages)

    publish = SimNode.publish

    def stale_publish(self, r, image, episode):  # image and joint stamps 0.5 s behind the clock, for one query
        if r["t"] >= int(prefix) and not self.did:
            self.did = True
            from rosgraph_msgs.msg import Clock
            from sensor_msgs.msg import Image
            t = round(r["t"] * 100_000_000)
            self.clk.publish(Clock(clock=Time(sec=t // 10**9, nanosec=t % 10**9)))
            time.sleep(0.05)
            m = Image(height=r["height"], width=r["width"], encoding="rgb8", step=r["width"] * 3)
            t -= 500_000_000
            m.header.stamp, m.header.frame_id = Time(sec=t // 10**9, nanosec=t % 10**9), f"fixed_camera/{episode}"
            m.data = image
            self.img.publish(m)
            return t + 500_000_000
        return publish(self, r, image, episode)
    n += 1
    node.did = False
    SimNode.publish = stale_publish
    res["faults"]["stale_image"] = node.run(e, n)
    SimNode.publish = publish

    def kill_ml(nd, t):
        if t == int(prefix) and procs["ml"].poll() is None:
            procs["ml"].kill()
            procs["ml"].wait()
    n += 1
    res["faults"]["lost_ml_process"] = node.run(e, n, kill_ml)
    ready(start_ml(f"{tmp}/ml.sock"))
    n += 1
    res["faults"]["after_restart"] = node.run(e, n)
    Path(out).write_text(json.dumps(res))
    for k, r in [("nominal", x) for x in res["nominal"]] + list(res["faults"].items()):
        rt = sorted(r["round_trip_s"])
        print(k, r["episode"], r["outcome"], "aborted:", r["aborted"], "holds", r["holds"], "rejected", r["rejected"],
              "median round trip ms", round(1e3 * rt[len(rt) // 2], 1) if rt else None)
finally:
    for p in procs.values():
        if p.poll() is None:
            p.terminate()
