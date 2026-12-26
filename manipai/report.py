"""Figures, tables, side-by-side demo and annotated failure trace. All imagery is simulation and labelled so."""
import json
from pathlib import Path

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

from .evaluate import paired, summarise

LABEL = {"expert": "Expert (privileged)", "bc": "One-step BC", "act": "ACT", "bc_s1": "One-step BC, seed 1", "act_s1": "ACT, seed 1"}
COLOR = {"expert": "#666666", "bc": "#f47230", "act": "#257de0"}
COND = {"id": "In distribution", "position": "Unseen position", "color": "Blue cube"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def group(rows):
    g = {}
    for r in rows:
        g.setdefault((r["policy"], r["condition"]), []).append(r)
    return g


def tables(rows):
    g, conds = group(rows), [c for c in COND if any(r["condition"] == c for r in rows)]
    names = list(dict.fromkeys(r["policy"] for r in rows))
    out = []
    for c in conds:
        out += [f"### {COND[c]}", "", "| Policy | Success | 95% Wilson | Reach | Grasp | Lift | Drop | Wrong place | Timeout | "
                "Forbidden contact | Median success time (sim s) |", "|" + "---|" * 11]
        for n in names:
            s = summarise(g[n, c])
            out.append(f"| {LABEL.get(n, n)} | {s['success']}/{s['n']} | {s['wilson95'][0]:.2f}–{s['wilson95'][1]:.2f} | "
                       f"{s['reach']} | {s['grasp']} | {s['lift']} | {s['drop']} | {s['wrong_placement']} | {s['timeout']} | "
                       f"{s['forbidden_contact']} | {s['success_time_s_median'] or '–'} |")
        out.append("")
    out += ["### Matched pairs, ACT against one-step BC", "",
            "| Condition | Training seed | Both | ACT only | BC only | Neither | Exact McNemar p |", "|---|---|---|---|---|---|---|"]
    for c, (x, y, seed) in [(c, k) for c in conds for k in (("act", "bc", 0), ("act_s1", "bc_s1", 1)) if (k[0], c) in g]:
        a, b = ({r["episode"]: r["success"] for r in g[n, c]} for n in (x, y))
        p = paired(a, b)
        out.append(f"| {COND[c]} | {seed} | {p['both']} | {p['wins']} | {p['losses']} | {p['neither']} | {p['mcnemar_p']:.3g} |")
    return "\n".join(out) + "\n"


def position_map(rows, cfg, path):
    g, s, e = group(rows), cfg["splits"], cfg["env"]
    names = [n for n in ("bc", "act") if any(r["policy"] == n for r in rows)]
    fig, ax = plt.subplots(1, len(names), figsize=(4.4 * len(names), 4.3), sharey=True, squeeze=False)
    for a, n in zip(ax[0], names):
        for y, tag in ((s["id_y"], "training region"), (s["shift_y"], "unseen strip")):
            a.add_patch(Rectangle((y[0], s["id_x"][0]), y[1] - y[0], s["id_x"][1] - s["id_x"][0], fill=False, ec=MUTED, lw=1,
                                  ls="-" if tag.startswith("t") else "--"))
            a.text(y[0], s["id_x"][1] + 0.004, tag, color=MUTED, fontsize=7.5)
        for c in ("id", "position"):
            for ok, mk in ((True, "o"), (False, "X")):
                q = np.array([r["cube_xy"] for r in g.get((n, c), []) if r["success"] == ok]).reshape(-1, 2)
                a.scatter(q[:, 1], q[:, 0], marker=mk, s=46, c="#257de0" if ok else "#dc3c3d", ec="white", lw=0.8, zorder=3,
                          label=("success" if ok else "failure") if c == "id" else None)
        a.set(title=LABEL[n], xlabel="cube start y (m)", aspect="equal", xlim=(-0.02, 0.31), ylim=(0.40, 0.625))
        a.grid(color=GRID, lw=0.6)
    ax[0][0].set_ylabel("cube start x (m)")
    ax[0][-1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, -0.42), ncol=2)
    fig.suptitle("Simulation: result by cube start position (red cube)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def failure_bars(rows, path):
    """Table-like matrix: earliest failed stage per policy and condition."""
    g = group(rows)
    keys = [(n, c) for c in COND for n in ("bc", "act") if (n, c) in g]
    stages = ["no_reach", "grasp_miss", "no_lift", "drop", "timeout_holding", "wrong_placement", "unsettled_in_bin", "success"]
    m = np.array([[sum(r["outcome"] == s for r in g[k]) for s in stages] for k in keys])
    fig, ax = plt.subplots(figsize=(8.2, 0.45 * len(keys) + 1.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
    ax.imshow(m, cmap=cmap, vmin=0, vmax=m.sum(1).max(), aspect="auto")
    for i, j in np.ndindex(m.shape):
        ax.text(j, i, m[i, j] or "·", ha="center", va="center", color="white" if m[i, j] > 0.45 * m.sum(1).max() else INK)
    ax.set_xticks(range(len(stages)), [s.replace("_", "\n") for s in stages])
    ax.set_yticks(range(len(keys)), [f"{COND[c]}, {LABEL[n]}" for n, c in keys])
    ax.tick_params(length=0)
    ax.set_title("Simulation: episodes by final outcome", fontsize=10)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_curves(runs, path):
    """runs: {label: (color, run dir)}. Joint error on development demonstrations; one axis."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for lab, (col, d) in runs.items():
        r = [json.loads(x) for x in (Path(d) / "log.jsonl").read_text().splitlines()]
        r = [x for x in r if "val_joint_mae" in x]
        ax.plot([x["step"] for x in r], [1e3 * x["val_joint_mae"] for x in r], color=col, lw=2, label=lab)
    ax.set(xlabel="training updates", ylabel="next-command joint error (mrad)", ylim=(0, None))
    ax.set_title("Offline error on development demonstrations", fontsize=10)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _font(n):
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), n)


def annotate(frame, title, t, events, done, outcome):
    """Label a frame with policy, simulated time, passed stages and, at the end, the result."""
    im = Image.new("RGB", (frame.shape[1], frame.shape[0] + 74), "white")
    im.paste(Image.fromarray(frame), (0, 28))
    d = ImageDraw.Draw(im)
    d.text((8, 5), title, fill=INK, font=_font(15))
    d.text((frame.shape[1] - 128, 7), f"sim {t:5.1f} s", fill=INK, font=_font(13))
    d.text((8, 32), "SIMULATION", fill="white", font=_font(11))
    y, x = frame.shape[0] + 34, 8
    for k in ("reach", "grasp", "lift", "release"):
        hit = events[k] is not None and events[k] <= t + 1e-6
        d.text((x, y), f"{k} {events[k]:.1f}s" if hit else k, fill=INK if hit else "#b0b0b0", font=_font(12))
        x += 88
    d.text((8, y + 18), ("SUCCESS" if outcome == "success" else "FAILED: " + outcome.replace("_", " ")) if done else "running",
           fill=INK if done else MUTED, font=_font(12))
    return np.asarray(im)


def side_by_side(results, dt, path):
    """results: [(title, row, frames)] from identical start states. Finished panels hold their last frame."""
    if len({r["start_hash"] for _, r, _ in results}) != 1:
        raise ValueError("start states differ")
    n = max(len(f) for _, _, f in results)
    video = [np.hstack([annotate(f[min(i, len(f) - 1)], t, min(i, len(f) - 1) * dt, r["events"], i >= len(f) - 1, r["outcome"])
                        for t, r, f in results]) for i in range(n)]
    video += [video[-1]] * 10
    write_video(path, video, round(1 / dt))
    return video


def write_video(path, frames, fps):
    h, w = frames[0].shape[:2]
    iio.imwrite(path, np.stack([f[: h // 2 * 2, : w // 2 * 2] for f in frames]), fps=fps, codec="libx264", macro_block_size=1)


def failure_figure(row, frames, trace, dt, path, title):
    """Six frames plus gripper, tool height and tool-cube distance against simulated time."""
    pick = np.linspace(0, len(trace) - 1, 6).astype(int)
    if row["min_step"] is not None:
        pick = np.unique(np.append(pick[[0, 1, 3, 5]], [row["min_step"], min(row["min_step"] + 6, len(trace) - 1)]))
    t = np.array([x["t"] for x in trace])
    tcp, cube = (np.array([x[k] for x in trace]) for k in ("tcp", "cube"))
    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(3, len(pick), height_ratios=[1.5, 1, 1])
    for j, i in enumerate(pick):
        a = fig.add_subplot(gs[0, j])
        a.imshow(frames[i]), a.axis("off"), a.set_title(f"t = {i * dt:.1f} s", fontsize=9)
    a = fig.add_subplot(gs[1, :])
    a.plot(t, 1e3 * np.linalg.norm(tcp[:, :2] - cube[:, :2], axis=1), color="#257de0", lw=2, label="horizontal tool-cube distance")
    a.plot(t, 1e3 * tcp[:, 2], color="#f47230", lw=2, label="tool height")
    a.plot(t, 1e3 * cube[:, 2], color="#00b894", lw=2, label="cube height")
    a.set_ylabel("mm"), a.grid(color=GRID, lw=0.6), a.legend(frameon=False, ncol=3, loc="upper right")
    b = fig.add_subplot(gs[2, :], sharex=a)
    b.plot(t, [x["cmd"][7] for x in trace], color="#257de0", lw=2, label="gripper command")
    b.plot(t, [x["state"][7] for x in trace], color="#f47230", lw=2, label="measured opening")
    b.set(ylabel="0 closed, 1 open", xlabel="simulated time (s)")
    b.grid(color=GRID, lw=0.6), b.legend(frameon=False, ncol=2, loc="upper right")
    fig.suptitle(f"SIMULATION: {title}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
