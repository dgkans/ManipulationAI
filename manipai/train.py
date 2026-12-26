"""Single-GPU trainer with a declared budget (updates and wall time), checkpoints and exact resume."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import digest, new_dir
from .data import IMG, chunk_index, load_arrays
from .policies import ACTION, STATE, build


def subset_stats(arr, rows):
    """Mean and std from the training rows only, in LeRobot's stats layout."""
    img = arr["image"][rows]
    s = {}
    px = img.shape[0] * img.shape[2] * img.shape[3]
    total, sq = np.zeros(3), np.zeros(3)
    for i in range(0, len(img), 256):
        b = img[i:i + 256].astype(np.float32) / 255
        total += b.sum((0, 2, 3), dtype=np.float64)
        sq += np.square(b).sum((0, 2, 3), dtype=np.float64)
    mean = total / px
    s[IMG] = {"mean": mean.reshape(3, 1, 1), "std": np.sqrt(sq / px - mean**2).reshape(3, 1, 1)}
    for k, a in ((STATE, arr["state"][rows]), (ACTION, arr["action"][rows])):
        s[k] = {"mean": a.mean(0), "std": a.std(0)}
    return {k: {n: torch.tensor(np.asarray(v), dtype=torch.float32) for n, v in d.items()} for k, d in s.items()}


class Data:
    """Dataset held as uint8 in device memory; no loader workers."""

    def __init__(self, arr, chunk, device):
        idx, pad = chunk_index(arr["episode"], chunk)
        self.img = torch.from_numpy(arr["image"]).to(device)
        self.state = torch.from_numpy(arr["state"]).to(device)
        self.action = torch.from_numpy(arr["action"]).to(device)
        self.idx, self.pad = torch.from_numpy(idx).to(device), torch.from_numpy(pad).to(device)

    def batch(self, rows):
        return {IMG: self.img[rows].float() / 255, STATE: self.state[rows], ACTION: self.action[self.idx[rows]],
                "action_is_pad": self.pad[rows]}


@torch.no_grad()
def val_error(policy, pre, post, data, n=256):
    """Mean absolute error of the next command in physical units, on held-out development demonstrations."""
    policy.eval()
    err = []
    for rows in torch.linspace(0, len(data.state) - 1, n, device=data.state.device).long().split(64):
        b = data.batch(rows)
        policy.reset()
        a = post(policy.select_action(pre({IMG: b[IMG], STATE: b[STATE]})))
        err.append((a - b[ACTION][:, 0].cpu()).abs())
    policy.reset()
    policy.train()
    e = torch.cat(err).mean(0)
    return {"val_joint_mae": e[:7].mean().item(), "val_grip_mae": e[7].item()}


def train(name, policy_cfg, dataset, val, out, steps, max_minutes, seed=0, episodes=None, save_every=2000,
          device="cuda", resume=False, stop_at=None):
    """stop_at ends early without changing the learning-rate schedule; used to test resume."""
    p, out = dict(policy_cfg), Path(out)
    arr = load_arrays(dataset)
    if episodes:
        keep = arr["episode"] < episodes
        arr = {k: v[keep] for k, v in arr.items()}
    stats = subset_stats(arr, slice(None))
    hw = list(arr["image"].shape[2:])
    torch.manual_seed(seed)
    policy, pre, post = build(p, hw, stats, device)
    groups = policy.get_optim_params() if p["kind"] == "act" else policy.get_optim_params(p["lr_backbone"])
    opt = torch.optim.AdamW(groups, lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / p["warmup"]) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    start, wall0 = 0, 0.0
    run = {"name": name, "policy": p, "dataset": str(dataset), "episodes": int(len(np.unique(arr["episode"]))),
           "frames": len(arr["state"]), "seed": seed, "steps": steps, "max_minutes": max_minutes,
           "params": sum(q.numel() for q in policy.parameters()), "data_hash": digest(arr["action"].tolist())}
    if resume:
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"][0])
        torch.cuda.set_rng_state(ck["rng"][1])
        start, wall0 = ck["step"], ck["wall_s"]
    else:
        new_dir(out)
        (out / "run.json").write_text(json.dumps(run, indent=1))
    data = Data(arr, p["chunk"], device)
    vdata = Data(load_arrays(val), p["chunk"], device) if val else None
    n = len(arr["state"])
    del arr
    torch.cuda.reset_peak_memory_stats()
    policy.train()
    t0, step, log = time.time(), start, open(out / "log.jsonl", "a")

    def save(tag):
        torch.save({"model": policy.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "rng": (torch.get_rng_state(), torch.cuda.get_rng_state()), "stats": stats, "hw": hw, "policy": p,
                    "wall_s": wall0 + time.time() - t0, "run": run}, out / f"{tag}.pt")

    limit = min(steps, stop_at or steps)
    while step < limit and (time.time() - t0) / 60 < max_minutes:
        rows = torch.randint(0, n, (p["batch"],), device=device)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = policy(pre(data.batch(rows)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(policy.parameters(), p["grad_clip"])
        if not torch.isfinite(g):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        opt.step()
        sched.step()
        step += 1
        if step % 100 == 0 or step == limit:
            rec = {"step": step, "loss": loss.item(), **parts, "grad_norm": g.item(), "lr": opt.param_groups[0]["lr"],
                   "examples": step * p["batch"], "wall_s": round(wall0 + time.time() - t0, 2),
                   "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
            if vdata and (step % 1000 == 0 or step == limit):
                rec |= val_error(policy, pre, post, vdata)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % save_every == 0:
            save(f"step{step:06d}")
    save("last")
    done = {"updates": step, "examples_seen": step * p["batch"], "wall_s": wall0 + time.time() - t0,
            "stopped_by": "updates" if step >= limit else "wall time",
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
    (out / "done.json").write_text(json.dumps(done, indent=1))
    return done
