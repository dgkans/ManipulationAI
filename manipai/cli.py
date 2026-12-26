"""Entry points: manipai setup | preview | expert | data | train | eval | replay | demo | report. See README.md."""
import argparse
import json
import subprocess
import sys

import numpy as np

from .config import ROOT, load_config, new_dir
from .manifest import load_manifest

MAN = ROOT / "configs/manifest.json"


def script(name, *args):
    sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], cwd=ROOT).returncode)


def find(ep):
    for v in load_manifest(MAN)["splits"].values():
        for e in v:
            if e["episode"] == ep:
                return e
    sys.exit(f"unknown episode {ep}")


def preview(a):
    import imageio.v3 as iio

    from .env import PickPlaceEnv
    out, env = new_dir(a.out), PickPlaceEnv(load_config())
    for e in ("dev_id_0000", "dev_position_0000", "dev_color_0000"):
        env.reset(find(e))
        iio.imwrite(out / f"{e}.png", env.render((360, 480)))
        iio.imwrite(out / f"{e}_policy_view.png", env.render())
    print("wrote", out)


def expert(a):
    from .env import PickPlaceEnv
    from .report import annotate, write_video
    from .rollout import rollout
    out, cfg = new_dir(a.out), load_config()
    env, rows = PickPlaceEnv(cfg), []
    for s in ("dev_id", "dev_position", "dev_color"):
        for i, e in enumerate(load_manifest(MAN)["splits"][s][: a.count]):
            row, fr, _ = rollout(env, e, record=i < 2, frame_hw=(360, 480))
            rows.append(row)
            if fr:
                dt = cfg["env"]["control_dt"]
                write_video(out / f"{e['episode']}.mp4", [annotate(f, "Expert (privileged)", k * dt, row["events"],
                            k == len(fr) - 1, row["outcome"]) for k, f in enumerate(fr)], round(1 / dt))
    (out / "expert.json").write_text(json.dumps(rows, indent=1))
    for s in ("id", "position", "color"):
        r = [x for x in rows if x["condition"] == s]
        print(s, f"{sum(x['success'] for x in r)}/{len(r)}", "forbidden contact:", sum(bool(x["forbidden"]) for x in r))


def replay(a):
    """Re-run stored commands from their original start state and compare with the stored trajectory."""
    from .env import PickPlaceEnv
    d = ROOT / a.data
    ep = next(e for e in json.loads((d / "manifest.json").read_text()) if e["episode"] == a.episode)
    z = np.load(d / "eval_channel" / f"{a.episode}.npz")
    env = PickPlaceEnv(load_config(), render=False)
    env.reset(ep)
    err = 0.0
    for c, u in zip(z["cube"], z["actions"]):
        err = max(err, float(np.abs(env.cube_pose()[:3] - c[:3]).max()))
        env.step(u)
    print(f"{a.episode}: {env.outcome()}, largest cube position difference {err:.2e} m")


def main():
    p = argparse.ArgumentParser(prog="manipai", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    q = sub.add_parser("preview"); q.add_argument("--out", default="runs/preview")
    q = sub.add_parser("expert"); q.add_argument("--out", default="runs/expert"); q.add_argument("--count", type=int, default=20)
    q = sub.add_parser("data"); q.add_argument("split"); q.add_argument("count", type=int); q.add_argument("name")
    q = sub.add_parser("replay"); q.add_argument("--data", default="data/train200"); q.add_argument("--episode", default="train_0000")
    for n in ("train", "eval", "demo", "report"):
        sub.add_parser(n, add_help=False)
    a, rest = p.parse_known_args()
    if a.cmd == "setup":
        script("check_setup.py")
    elif a.cmd == "data":
        script("collect.py", a.split, a.count, a.name)
    elif a.cmd in ("train", "eval", "demo", "report"):
        script({"train": "train.py", "eval": "evaluate.py", "demo": "demo.py", "report": "report.py"}[a.cmd], *rest)
    else:
        {"preview": preview, "expert": expert, "replay": replay}[a.cmd](a)


if __name__ == "__main__":
    main()
