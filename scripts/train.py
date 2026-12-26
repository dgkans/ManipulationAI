"""scripts/train.py KIND OUT --steps N --max-minutes M [--episodes N] [--seed S] [--resume]"""
import argparse
import json

import yaml

from manipai.config import ROOT
from manipai.train import train

a = argparse.ArgumentParser()
a.add_argument("kind", choices=["act", "bc", "state_only"]), a.add_argument("out")
a.add_argument("--data", default="data/train200"), a.add_argument("--val", default="data/val20")
a.add_argument("--steps", type=int, required=True), a.add_argument("--max-minutes", type=float, required=True)
a.add_argument("--episodes", type=int), a.add_argument("--seed", type=int, default=0)
a.add_argument("--save-every", type=int, default=2000), a.add_argument("--resume", action="store_true")
a = a.parse_args()
p = yaml.safe_load((ROOT / "configs/policies.yaml").read_text())[a.kind]
print(json.dumps(train(a.out, p, ROOT / a.data, ROOT / a.val if a.val != "none" else None, a.out, a.steps,
                       a.max_minutes, a.seed, a.episodes, a.save_every, resume=a.resume)))
