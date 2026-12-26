"""Simulation process (virtual environment): owns MuJoCo, steps on request, never sees ROS."""
import sys

import numpy as np

import wire
from manipai.config import ROOT, load_config
from manipai.env import PickPlaceEnv
from manipai.manifest import load_manifest

env = PickPlaceEnv(load_config())
eps = {e["episode"]: e for v in load_manifest(ROOT / "configs/manifest.json")["splits"].values() for e in v}


def handle(head, _):
    if head["op"] == "reset":
        obs = env.reset(eps[head["episode"]])
    elif head["op"] == "step":
        env.step(np.array(head["action"]))
        obs = env.obs()
    else:
        raise ConnectionError("bye")
    h, w, _ = obs["image"].shape
    return {"state": obs["state"].astype(float).tolist(), "height": h, "width": w, "done": env.done, "t": env.t,
            "cmd": env.cmd.tolist(), "low": env.low.tolist(), "high": env.high.tolist(),
            "cube": env.cube_pose()[:3].tolist(), "summary": env.summary()}, obs["image"].tobytes()


wire.serve(sys.argv[1], handle)
