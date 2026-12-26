"""Side-by-side demo from one start state, plus an annotated failure trace.

scripts/demo.py EPISODE OUT_DIR --act CKPT --bc CKPT [--prefix N] [--trace act|bc]
"""
import argparse
import json

import numpy as np
from PIL import Image

from manipai.cli import find
from manipai.config import ROOT, load_config, new_dir
from manipai.env import PickPlaceEnv
from manipai.policies import PolicyRunner
from manipai.report import LABEL, failure_figure, side_by_side
from manipai.rollout import rollout, warmup

a = argparse.ArgumentParser()
a.add_argument("episode"), a.add_argument("out"), a.add_argument("--act", required=True), a.add_argument("--bc", required=True)
a.add_argument("--prefix", type=int), a.add_argument("--trace", choices=["act", "bc"])
a = a.parse_args()
cfg, ep = load_config(), find(a.episode)
env, out, dt = PickPlaceEnv(cfg), new_dir(ROOT / a.out), cfg["env"]["control_dt"]
res = []
for n, path in (("expert", None), ("bc", a.bc), ("act", a.act)):
    r = PolicyRunner(ROOT / path, **({"prefix": a.prefix} if n == "act" and a.prefix else {})) if path else None
    if r:
        warmup(r, cfg["env"]["image_hw"])
    row, fr, tr = rollout(env, ep, r, record=True, frame_hw=(300, 400), trace=True)
    res.append((LABEL[n], row, fr))
    print(n, row["outcome"], row["events"])
    if n == a.trace:
        d = [np.linalg.norm(np.array(x["tcp"]) - x["cube"]) for x in tr]
        failure_figure({**row, "min_step": int(np.argmin(d))}, fr, tr, dt, out / "trace.png",
                       f"{LABEL[n]}, {a.episode}, {row['outcome'].replace('_', ' ')}")
        (out / "trace.json").write_text(json.dumps({"result": {k: v for k, v in row.items() if not k.endswith("_s")}, "trace": tr}))
video = side_by_side(res, dt, out / "original_speed.mp4")
ims = [Image.fromarray(f).resize((f.shape[1] * 3 // 4, f.shape[0] * 3 // 4)) for f in video[::2]]
ims[0].save(out / "preview.gif", save_all=True, append_images=ims[1:], duration=int(2000 * dt), loop=0)
