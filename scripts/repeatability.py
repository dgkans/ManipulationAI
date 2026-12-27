"""Repeat rollouts of the same scenes in one process; then compare in-process ACT with the ROS adapter run.

scripts/repeatability.py OUT.json BC_CKPT ACT_CKPT PREFIX ROS.json
"""
import json
import sys

import numpy as np

from manipai.cli import find
from manipai.config import load_config
from manipai.env import PickPlaceEnv
from manipai.policies import PolicyRunner
from manipai.rollout import rollout

out, bc, act, prefix, ros = sys.argv[1:]
env, res = PickPlaceEnv(load_config()), {}
runs = {"bc": PolicyRunner(bc), "act": PolicyRunner(act, prefix=int(prefix))}


def gap(a, b):
    n = min(len(a), len(b))
    return 1e3 * float(np.abs(np.array(a[:n]) - np.array(b[:n])).max())


ims = [env.reset(find("dev_id_0003"))["image"] for _ in range(5)]
res["render_repeat_max_pixel_diff"] = int(max(np.abs(ims[0].astype(int) - x).max() for x in ims))
for n, r in runs.items():
    o = env.reset(find("dev_id_0003"))
    a = []
    for _ in range(5):
        r.reset()
        a.append(r.act(o))
    res[f"{n}_repeat_max_action_diff"] = float(max(np.abs(a[0] - x).max() for x in a))
    rows = []
    for i in range(10):
        e = find(f"dev_id_{i:04d}")
        x, y = (rollout(env, e, r, trace=True) for _ in range(2))
        rows.append({"episode": e["episode"], "outcomes": [x[0]["outcome"], y[0]["outcome"]],
                     "cube_gap_mm": gap([t["cube"] for t in x[2]], [t["cube"] for t in y[2]])})
    res[f"{n}_rollouts"] = rows
    print(n, "outcome changed:", sum(len(set(q["outcomes"])) > 1 for q in rows), "of", len(rows), "max cube gap mm", max(q["cube_gap_mm"] for q in rows))
cmp = []
for q in json.load(open(ros))["nominal"]:
    row, _, t = rollout(env, find(q["episode"]), runs["act"], trace=True)
    cmp.append({"episode": q["episode"], "ros": q["outcome"], "in_process": row["outcome"], "steps": [q["steps"], row["steps"]],
                "cube_gap_mm": gap(q["cube"][:-1], [x["cube"] for x in t][1:])})
res["ros_vs_in_process"] = cmp
open(out, "x").write(json.dumps(res, indent=1))
print({k: v for k, v in res.items() if k.endswith("diff")})
print(*cmp, sep="\n")
