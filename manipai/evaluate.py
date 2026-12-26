"""Paired closed-loop evaluation, freeze file and summary statistics."""
import collections
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from .config import ROOT, digest, file_digest
from .env import PickPlaceEnv
from .manifest import load_manifest

MANIFEST = ROOT / "configs/manifest.json"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired(a, b):
    """a, b: {episode: success}. Wins and losses of a over b and exact two-sided McNemar p value."""
    if a.keys() != b.keys():
        raise ValueError("policies were not run on the same episodes")
    w = sum(a[k] and not b[k] for k in a)
    l = sum(b[k] and not a[k] for k in a)
    n = w + l
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n) if n else 1.0
    return {"wins": w, "losses": l, "both": sum(a[k] and b[k] for k in a),
            "neither": sum(not a[k] and not b[k] for k in a), "mcnemar_p": p}


def code_hashes():
    files = sorted([*ROOT.glob("manipai/*.py"), *ROOT.glob("configs/*"), *ROOT.glob("assets/franka_emika_panda/*.xml")])
    return {str(f.relative_to(ROOT)): file_digest(f) for f in files}


def freeze(cfg, policies, splits, path):
    """Record everything that defines the held-out run. Must exist before the run, and is verified by it."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    pip = subprocess.run([str(ROOT / ".venv/bin/pip"), "freeze"], capture_output=True, text=True).stdout
    rec = {"policies": {k: {**v, "sha256": file_digest(ROOT / v["path"])} for k, v in policies.items()},
           "splits": {s: load_manifest(MANIFEST)["hashes"][s] for s in splits}, "config_hash": digest(cfg),
           "success": cfg["success"], "deadline_s": cfg["env"]["deadline_s"], "code": code_hashes(),
           "dependencies_sha256": digest(pip)}
    path.write_text(json.dumps(rec, indent=1))
    return rec


def verify_freeze(cfg, path):
    rec = json.loads(Path(path).read_text())
    if rec["config_hash"] != digest(cfg) or rec["code"] != code_hashes():
        raise RuntimeError("code or configuration changed after the freeze")
    for k, v in rec["policies"].items():
        if file_digest(ROOT / v["path"]) != v["sha256"]:
            raise RuntimeError(f"checkpoint for {k} changed after the freeze")
    return rec


def run_eval(cfg, name, path, splits, out, count=None, prefix=None, image_mode="normal", freeze_file=None):
    """Evaluate one policy (path None = expert) on manifest splits. Appends one JSON row per episode."""
    from .policies import PolicyRunner
    from .rollout import rollout, warmup
    man = load_manifest(MANIFEST)["splits"]
    if any(s.startswith("test") for s in splits):
        if not freeze_file:
            raise RuntimeError("held-out splits need a freeze file")
        rec = verify_freeze(cfg, freeze_file)
        want = rec["policies"].get(name, {"path": None})
        if path and (want["path"] != str(path) or want.get("prefix") != prefix):
            raise RuntimeError("policy settings differ from the freeze file")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    env = PickPlaceEnv(cfg)
    kw = {"prefix": prefix} if prefix else {}
    runner = PolicyRunner(ROOT / path, image_mode=image_mode, **kw) if path else None
    if runner:
        warmup(runner, cfg["env"]["image_hw"])
    with open(out, "x") as f:
        for s in splits:
            eps = man[s][:count]
            for i, ep in enumerate(eps):
                if image_mode == "swapped":  # constant start image of the next layout: plausible but wrong
                    env.reset(eps[(i + 1) % len(eps)])
                    runner.bank = env.render()
                row, _, _ = rollout(env, ep, runner)
                f.write(json.dumps({"policy": name, "split": s, "prefix": prefix, "image_mode": image_mode, **row}) + "\n")
                f.flush()


def read_rows(paths):
    return [json.loads(x) for p in paths for x in Path(p).read_text().splitlines()]


def summarise(rows):
    """Metrics for one policy on one split."""
    n = len(rows)
    ev = lambda k: sum(r["events"][k] is not None for r in rows)
    k = ev("success")
    t = [r["events"]["success"] for r in rows if r["success"]]
    inf = np.array([x for r in rows for x in r["infer_s"]]) * 1e3
    loop = np.array([x for r in rows for x in r["loop_s"]]) * 1e3
    rend = np.array([x for r in rows for x in r["render_s"]]) * 1e3
    pct = lambda a: [round(float(np.percentile(a, q)), 2) for q in (50, 95)] if len(a) else None
    lo, hi = wilson(k, n)
    return {"n": n, "success": k, "rate": k / n, "wilson95": [round(lo, 3), round(hi, 3)], "reach": ev("reach"),
            "grasp": ev("grasp"), "lift": ev("lift"), "drop": sum(r["outcome"] == "drop" for r in rows),
            "wrong_placement": sum(r["outcome"] == "wrong_placement" for r in rows),
            "timeout": sum(r["timeout"] for r in rows), "forbidden_contact": sum(bool(r["forbidden"]) for r in rows),
            "errors": sum(r["error"] is not None for r in rows),
            "success_time_s_median": round(float(np.median(t)), 2) if t else None,
            "outcomes": dict(collections.Counter(r["outcome"] for r in rows)),
            "sim_s": round(sum(r["sim_time"] for r in rows), 1), "wall_s": round(sum(r["wall_s"] for r in rows), 1),
            "infer_ms_p50_p95": pct(inf), "loop_ms_p50_p95": pct(loop), "render_ms_p50_p95": pct(rend),
            "missed_100ms_deadlines": int((loop > 100).sum()), "control_steps": len(loop)}
