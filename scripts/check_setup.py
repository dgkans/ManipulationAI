"""Milestone 0 check: hardware, versions, CUDA training step, two rendered frames and an episode round trip."""
import json
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torchvision
from OpenGL import GL

from manipai.config import ROOT, load_config
from manipai.data import audit, collect
from manipai.env import PickPlaceEnv
from manipai.manifest import sample_episode

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/setup"
out.mkdir(parents=True, exist_ok=True)
cfg, r = load_config(), {}
mem = dict(x.split(":") for x in Path("/proc/meminfo").read_text().splitlines())
r["host"] = {"python": platform.python_version(), "kernel": platform.release(),
             "cpu": next(x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x),
             "mem_total": mem["MemTotal"].strip(), "mem_available": mem["MemAvailable"].strip()}
r["versions"] = {p: version(p) for p in ("torch", "torchvision", "torchcodec", "mujoco", "lerobot", "datasets", "numpy", "av")}
dev = "cuda" if torch.cuda.is_available() else "cpu"
r["torch"] = {"device": dev, "cuda_build": torch.version.cuda}
if dev == "cuda":
    p = torch.cuda.get_device_properties(0)
    r["torch"] |= {"name": p.name, "vram_mib": p.total_memory // 2**20, "capability": torch.cuda.get_device_capability(),
                   "bf16": torch.cuda.is_bf16_supported()}
net = torchvision.models.resnet18(weights=None).to(dev)
for _ in range(5):
    t = time.time()
    net(torch.randn(8, 3, 180, 240, device=dev)).square().mean().backward()
    if dev == "cuda":
        torch.cuda.synchronize()
r["torch"] |= {"fwd_bwd_ms": round((time.time() - t) * 1e3, 1),
               "grads_finite": all(torch.isfinite(q.grad).all().item() for q in net.parameters())}
if dev == "cuda":
    r["torch"]["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
env = PickPlaceEnv(cfg)
a = env.reset(sample_episode(cfg, "dev_id", 1))["image"]
r["render"] = {"gl_renderer": GL.glGetString(GL.GL_RENDERER).decode()}
b = env.reset(sample_episode(cfg, "dev_color", 7))["image"]
iio.imwrite(out / "frame_red.png", a), iio.imwrite(out / "frame_blue.png", b)
red = (a[..., 0] > 150) & (a[..., 1] < 70) & (a[..., 2] < 70)
blue = (b[..., 2] > 100) & (b[..., 0] < 70)
r["render"] |= {"shape": a.shape, "dtype": str(a.dtype), "red_px": int(red.sum()), "blue_px": int(blue.sum()),
                "black_background_on_top": bool(a[:4].mean() < 40 < a[-4:].mean()), "mean_abs_diff": float(np.abs(a.astype(int) - b).mean())}
with tempfile.TemporaryDirectory() as d:
    collect(cfg, [sample_episode(cfg, "train", 9000)], Path(d) / "x", "roundtrip")
    r["roundtrip"] = audit(Path(d) / "x", cfg, 1)["checks"]
r["passed"] = bool(r["torch"]["grads_finite"] and red.sum() > 20 and blue.sum() > 20 and r["render"]["black_background_on_top"]
                   and all(r["roundtrip"].values()))
(out / "setup.json").write_text(json.dumps(r, indent=1))
print(json.dumps(r, indent=1))
sys.exit(not r["passed"])
