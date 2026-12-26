"""Uncontended latency on this machine: network call, rendering, physics step and full control loop, one environment.

scripts/latency.py OUT.json NAME=CKPT[:PREFIX] ...
"""
import json
import sys
import time

import numpy as np
import torch

from manipai.cli import find
from manipai.config import load_config
from manipai.env import PickPlaceEnv
from manipai.policies import PolicyRunner
from manipai.rollout import rollout, warmup

cfg, res = load_config(), {}
env = PickPlaceEnv(cfg)
pct = lambda x: {"p50_ms": round(1e3 * float(np.percentile(x, 50)), 2), "p95_ms": round(1e3 * float(np.percentile(x, 95)), 2), "n": len(x)}
obs = env.reset(find("dev_id_0000"))
rend, phys = [], []
for _ in range(100):
    t = time.perf_counter(); env.render(); rend.append(time.perf_counter() - t)
    t = time.perf_counter(); env.step(env.cmd); phys.append(time.perf_counter() - t)
res["render"], res["physics_100ms_sim"] = pct(rend[5:]), pct(phys)
for a in sys.argv[2:]:
    name, path = a.split("=")
    path, _, pre = path.partition(":")
    r = PolicyRunner(path, **({"prefix": int(pre)} if pre else {}))
    warmup(r, cfg["env"]["image_hw"], 30)
    call = []
    for _ in range(200):
        r.reset()
        torch.cuda.synchronize()
        t = time.perf_counter(); r.act(obs); torch.cuda.synchronize(); call.append(time.perf_counter() - t)
    loop, sim, wall = [], 0, 0
    for i in range(8):
        row, _, _ = rollout(env, find(f"dev_id_{i:04d}"), r)
        loop += row["loop_s"]; sim += row["sim_time"]; wall += row["wall_s"]
    res[name] = {"policy_call": pct(call), "control_loop": pct(loop), "missed_100ms": int((np.array(loop) > 0.1).sum()),
                 "sim_s": round(sim, 1), "wall_s": round(wall, 1)}
open(sys.argv[1], "x").write(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
