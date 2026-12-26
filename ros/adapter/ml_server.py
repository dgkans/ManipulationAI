"""ML process (virtual environment): image and state in, action chunk out, over a Unix socket."""
import sys
import time

import numpy as np

import wire
from manipai.config import load_config
from manipai.env import PickPlaceEnv
from manipai.policies import PolicyRunner
from manipai.rollout import warmup

sock, ckpt, prefix = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = load_config()
env = PickPlaceEnv(cfg, render=False)  # used only for the command limits
runner = PolicyRunner(ckpt)
warmup(runner, cfg["env"]["image_hw"])


def handle(head, blob):
    t = time.perf_counter()
    img = np.frombuffer(blob, np.uint8).reshape(head["height"], head["width"], 3)
    c = runner.act_chunk({"image": img, "state": np.array(head["state"], np.float32)}, prefix)
    c = np.clip(c, env.low, env.high)
    return {"commands": c.ravel().tolist(), "infer_s": time.perf_counter() - t}, b""


wire.serve(sock, handle)
