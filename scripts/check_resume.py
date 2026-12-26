"""Train 40 updates straight, and 20 + resume to 40; report the largest prediction difference on fixed inputs."""
import sys

import torch
import yaml

from manipai.config import ROOT
from manipai.data import IMG, load_arrays
from manipai.policies import STATE, load_checkpoint
from manipai.train import train

out, data = sys.argv[1], ROOT / "data/pilot10"
P = yaml.safe_load((ROOT / "configs/policies.yaml").read_text())
arr = load_arrays(data)
for kind in ("bc", "act"):
    a = dict(policy_cfg=P[kind], dataset=data, val=None, steps=40, max_minutes=2)
    train("a", out=f"{out}/{kind}_a", **a)
    train("b", out=f"{out}/{kind}_b", stop_at=20, **a)
    train("b", out=f"{out}/{kind}_b", resume=True, **a)
    pred = []
    for r in ("a", "a", "b"):
        pol, pre, post, _ = load_checkpoint(f"{out}/{kind}_{r}/last.pt")
        x = pre({IMG: torch.from_numpy(arr["image"][:16]).cuda().float() / 255, STATE: torch.from_numpy(arr["state"][:16]).cuda()})
        pred.append(post(pol.select_action(x)))
    print(kind, "reload diff", (pred[0] - pred[1]).abs().max().item(), "resume diff", (pred[0] - pred[2]).abs().max().item(), flush=True)
