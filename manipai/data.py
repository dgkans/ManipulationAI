"""Collect demonstrations into a LeRobotDataset (v3) and audit it. Ground truth is written to a separate channel."""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .config import digest, file_digest, new_dir
from .env import ACTION_NAMES, STATE_NAMES, PickPlaceEnv
from .expert import STAGES, Expert

IMG = "observation.images.fixed"
TASK = "pick up the cube and place it in the bin"
HOLD_STEPS = 5  # extra demonstrated steps after success, so policies see a stationary end


def features(hw):
    return {IMG: {"dtype": "video", "shape": (*hw, 3), "names": ["height", "width", "channels"]},
            "observation.state": {"dtype": "float32", "shape": (8,), "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES}}


def collect(cfg, episodes, out, name):
    """Run the expert on every manifest entry. Only successes without forbidden contact are accepted."""
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = new_dir(out)
    env = PickPlaceEnv(cfg)
    ds = LeRobotDataset.create(f"local/{name}", fps=round(1 / cfg["env"]["control_dt"]),
                               features=features(cfg["env"]["image_hw"]), root=out / "lerobot", robot_type="panda_sim",
                               use_videos=True, rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=12, g=2))
    (out / "eval_channel").mkdir()
    log, t0 = [], time.time()
    for ep in episodes:
        obs, x = env.reset(ep), Expert(env)
        x.reset()
        frames, truth, after = [], {"cube": [], "tcp": [], "stage": [], "qpos": []}, 0
        while env.t < env.max_steps and after < HOLD_STEPS:
            truth["cube"].append(env.cube_pose())
            truth["tcp"].append(env.tcp_pos())
            truth["qpos"].append(env.d.qpos.copy())
            # Round to float32 first, so the stored command is exactly the applied one.
            a = env.bound(x.act().astype(np.float32)).astype(np.float32)
            truth["stage"].append(STAGES.index(x.stage))
            frames.append({IMG: obs["image"], "observation.state": obs["state"], "action": a})
            env.step(a)
            obs = env.obs()
            after += env.success
        s = env.summary()
        ok = s["success"] and not s["forbidden"]
        rec = {"episode": ep["episode"], "accepted": ok, "dataset_index": None, "frames": len(frames),
               "stage_times": x.log, **s}
        if ok:
            rec["dataset_index"] = ds.num_episodes
            for f in frames:
                ds.add_frame({**f, "task": TASK})
            ds.save_episode()
        np.savez_compressed(out / "eval_channel" / f"{ep['episode']}.npz", final_cube=env.cube_pose(),
                            actions=np.array([f["action"] for f in frames]), **{k: np.array(v) for k, v in truth.items()})
        log.append(rec)
    ds.finalize()
    wall = time.time() - t0
    acc = [r for r in log if r["accepted"]]
    size = sum(f.stat().st_size for f in (out / "lerobot").rglob("*") if f.is_file())
    info = {"name": name, "attempts": len(log), "accepted": len(acc), "excluded": len(log) - len(acc),
            "filter": "success and no forbidden contact", "frames": sum(r["frames"] for r in acc),
            "outcomes": {o: sum(r["outcome"] == o for r in log) for o in {r["outcome"] for r in log}},
            "manifest_hash": digest(episodes), "wall_s": wall, "bytes": size,
            "bytes_per_episode": size / max(len(acc), 1), "s_per_attempt": wall / len(log), "config": cfg}
    (out / "episodes.json").write_text(json.dumps(log, indent=1))
    (out / "manifest.json").write_text(json.dumps(episodes, indent=1))
    (out / "info.json").write_text(json.dumps(info, indent=1))
    shutil.rmtree(out / "lerobot" / "images", ignore_errors=True)
    return info


def open_dataset(out, chunk=None, fps=10, **kw):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    d = {"action": [i / fps for i in range(chunk)]} if chunk else None
    return LeRobotDataset(f"local/{Path(out).name}", root=Path(out) / "lerobot", delta_timestamps=d, **kw)


def load_arrays(out, cache=True):
    """Decode the whole dataset once: uint8 CHW images, states, actions, episode index."""
    out = Path(out)
    f = out / "decoded.npz"
    if cache and f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    ds = open_dataset(out, return_uint8=True)
    items = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=0)
    cols = {"image": [], "state": [], "action": [], "episode": []}
    for b in items:
        cols["image"].append(b[IMG].numpy())
        cols["state"].append(b["observation.state"].numpy())
        cols["action"].append(b["action"].numpy())
        cols["episode"].append(b["episode_index"].numpy())
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    if cache:
        np.savez(f, **arr)
    return arr


def chunk_index(episode, chunk):
    """Row indices (N, chunk) and padding mask. Padding repeats the last row of the same episode."""
    n = len(episode)
    ends = np.flatnonzero(np.append(episode[1:] != episode[:-1], True))
    end = ends[np.searchsorted(ends, np.arange(n))]
    idx = np.arange(n)[:, None] + np.arange(chunk)
    return np.minimum(idx, end[:, None]), idx > end[:, None]


def audit(out, cfg, replays=5):
    """Check schema, counts, decoded video, boundaries, padding and statistics; replay stored commands."""
    out = Path(out)
    info = json.loads((out / "info.json").read_text())
    eps = {e["episode"]: e for e in json.loads((out / "manifest.json").read_text())}
    acc = [r for r in json.loads((out / "episodes.json").read_text()) if r["accepted"]]
    chunk = 20
    ds = open_dataset(out, chunk)
    arr = load_arrays(out)
    ch, rep = {}, {"dataset": info["name"], "episodes": ds.num_episodes, "frames": ds.num_frames}
    ch["counts"] = ds.num_episodes == len(acc) and ds.num_frames == info["frames"] == len(arr["state"])
    ch["features"] = {k for k in ds.features} == {IMG, "observation.state", "action", "timestamp", "frame_index",
                                                  "episode_index", "index", "task_index"}
    ch["schema"] = tuple(ds.features["action"]["shape"]) == (8,) and arr["image"].shape[1:] == (3, *cfg["env"]["image_hw"])
    ch["finite"] = bool(np.isfinite(arr["state"]).all() and np.isfinite(arr["action"]).all())
    env = PickPlaceEnv(cfg)
    ch["action_bounds"] = bool((arr["action"] >= env.low - 1e-6).all() and (arr["action"] <= env.high + 1e-6).all())
    idx, pad = chunk_index(arr["episode"], chunk)
    ch["chunks_stay_in_episode"] = bool((arr["episode"][idx] == arr["episode"][:, None]).all())
    probe = np.linspace(0, len(ds) - 1, 12).astype(int).tolist() + (np.flatnonzero(np.diff(arr["episode"]))[:4]).tolist()
    ch["lerobot_chunks_match"] = all(
        np.array_equal(ds[i]["action_is_pad"].numpy(), pad[i]) and np.array_equal(ds[i]["action"].numpy(), arr["action"][idx[i]])
        for i in probe)
    st = ds.meta.stats
    ch["stats_match_rows"] = all(np.allclose(st[k]["mean"], arr[a].mean(0), atol=1e-3) and np.allclose(st[k]["std"], arr[a].std(0), atol=1e-3)
                                 for k, a in (("action", "action"), ("observation.state", "state")))
    psnr, outcomes, drift, state_err = [], [], [], []
    for r in acc[:replays]:
        rows = np.flatnonzero(arr["episode"] == r["dataset_index"])
        z = np.load(out / "eval_channel" / f"{r['episode']}.npz")
        obs = env.reset(eps[r["episode"]])
        for t, i in enumerate(rows):
            mse = np.mean((obs["image"].transpose(2, 0, 1).astype(float) - arr["image"][i]) ** 2)
            psnr.append(10 * np.log10(255**2 / max(mse, 1e-9)))
            state_err.append(np.abs(obs["state"] - arr["state"][i]).max())
            drift.append(np.abs(env.cube_pose()[:3] - z["cube"][t][:3]).max())
            env.step(arr["action"][i])
            obs = env.obs()
        outcomes.append(env.success)
    ch["replay_outcome"] = all(outcomes)
    ch["replay_state"] = max(state_err) < 1e-4
    ch["replay_cube"] = max(drift) < 1e-4
    ch["video_psnr_above_30"] = min(psnr) > 30
    rep |= {"checks": {k: bool(v) for k, v in ch.items()}, "passed": all(ch.values()), "psnr_min_db": min(psnr),
            "psnr_mean_db": float(np.mean(psnr)), "replayed": len(outcomes), "max_state_err": float(max(state_err)),
            "max_cube_err_m": float(max(drift)), "steps_per_episode": [int(np.bincount(arr["episode"]).min()), int(np.bincount(arr["episode"]).max())],
            "stats_source": "this dataset only", "stats_hash": file_digest(out / "lerobot/meta/stats.json")}
    (out / "audit.json").write_text(json.dumps(rep, indent=1))
    return rep
