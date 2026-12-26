"""Initial configurations for every split, fixed before any data is collected."""
import json
from pathlib import Path

import numpy as np

from .config import digest

CONDITIONS = ("id", "position", "color")
# split -> (base seed, condition)
SPLITS = {"train": (100_000, "id"), "dev_id": (200_000, "id"), "dev_position": (210_000, "position"),
          "dev_color": (220_000, "color"), "test_id": (300_000, "id"), "test_position": (310_000, "position"),
          "test_color": (320_000, "color")}


def sample_episode(cfg, split, index, attempt=0):
    base, cond = SPLITS[split]
    s = cfg["splits"]
    seed = base + index
    rng = np.random.default_rng([seed, attempt])
    y = s["shift_y"] if cond == "position" else s["id_y"]
    return {"episode": f"{split}_{index:04d}", "split": split, "condition": cond, "seed": seed, "attempt": attempt,
            "cube_xy": [float(rng.uniform(*s["id_x"])), float(rng.uniform(*y))],
            "cube_yaw": float(rng.uniform(-s["yaw"], s["yaw"])),
            "start_q_noise": rng.uniform(-s["start_noise"], s["start_noise"], 7).tolist(),
            "rgba": s["shift_rgba"] if cond == "color" else s["train_rgba"]}


def build_manifest(cfg, counts):
    out, used = {}, []
    for split, n in counts.items():
        out[split] = []
        for i in range(n):
            for attempt in range(1000):
                ep = sample_episode(cfg, split, i, attempt)
                xy = np.array(ep["cube_xy"])
                if not used or np.linalg.norm(np.array(used) - xy, axis=1).min() >= cfg["splits"]["min_layout_gap"]:
                    break
            else:
                raise RuntimeError("could not place a layout with the required gap")
            used.append(xy)
            out[split].append(ep)
    return {"splits": out, "hashes": {k: digest(v) for k, v in out.items()}}


def save_manifest(man, path):
    p = Path(path)
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(man, indent=1))


def load_manifest(path):
    man = json.loads(Path(path).read_text())
    for k, v in man["splits"].items():
        if digest(v) != man["hashes"][k]:
            raise ValueError(f"split {k} does not match its recorded hash")
    return man
