"""Signed tool-minus-cube offset at closest approach on development scenes (red cube) for one policy checkpoint.

scripts/failure_analysis.py OUT.json CKPT [PREFIX]
"""
import json
import sys

import numpy as np

from manipai.config import load_config
from manipai.env import PickPlaceEnv
from manipai.evaluate import MANIFEST
from manipai.manifest import load_manifest
from manipai.policies import PolicyRunner
from manipai.rollout import rollout

cfg, man = load_config(), load_manifest(MANIFEST)["splits"]
env = PickPlaceEnv(cfg)
r = PolicyRunner(sys.argv[2], **({"prefix": int(sys.argv[3])} if len(sys.argv) > 3 else {}))
rows = []
for s in ("dev_id", "dev_position"):
    for ep in man[s]:
        row, _, tr = rollout(env, ep, r, trace=True)
        d = np.array([np.array(x["tcp"][:2]) - ep["cube_xy"] for x in tr])
        low = [i for i, x in enumerate(tr) if x["tcp"][2] < 0.09] or [int(np.argmin([x["tcp"][2] for x in tr]))]
        i = min(low, key=lambda j: np.linalg.norm(d[j]))
        rows.append({"episode": ep["episode"], "y": ep["cube_xy"][1], "success": row["success"], "outcome": row["outcome"],
                     "dx_mm": 1e3 * d[i][0], "dy_mm": 1e3 * d[i][1]})
open(sys.argv[1], "x").write(json.dumps(rows, indent=1))
for s in ("dev_id", "dev_position"):
    for ok in (True, False):
        q = [x for x in rows if x["episode"].startswith(s) and x["success"] == ok]
        if q:
            print(s, "success" if ok else "failure", len(q), "mean dy %.1f mm (range %.1f..%.1f), mean dx %.1f mm" % (
                np.mean([x["dy_mm"] for x in q]), min(x["dy_mm"] for x in q), max(x["dy_mm"] for x in q), np.mean([x["dx_mm"] for x in q])))
