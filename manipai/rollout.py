"""Closed-loop rollouts with timing. Images reach the policy exactly as rendered."""
import time

import numpy as np
import torch

from .config import digest
from .expert import Expert


def rollout(env, ep, runner=None, record=False, frame_hw=None, trace=False):
    """runner=None runs the privileged expert. Returns the result row and optional frames/trace."""
    obs = env.reset(ep)
    x = None
    if runner is None:
        x = Expert(env)
        x.reset()
    else:
        runner.reset(ep)
    start = digest([env.d.qpos.tolist(), env.d.qvel.tolist()])
    infer, loop, rend, frames, tr = [], [], [], [], []
    error, wall = None, time.perf_counter()
    while not env.done:
        if record:
            frames.append(env.render(frame_hw))
        t0 = time.perf_counter()
        try:
            if x:
                a = x.act()
            else:
                query = runner.queries_policy()
                a = runner.act(obs)
                if query:
                    infer.append(time.perf_counter() - t0)
        except ValueError as e:
            error = str(e)
            break
        if trace:
            tr.append({"t": env.t * env.e["control_dt"], "cmd": a.tolist(), "state": env.state().tolist(),
                       "tcp": env.tcp_pos().tolist(), "cube": env.cube_pose()[:3].tolist(), "touch": env.touch,
                       "both_fingers": env.held})
        env.step(a)
        t1 = time.perf_counter()
        obs = env.obs() if runner is not None else None
        t2 = time.perf_counter()
        rend.append(t2 - t1)
        loop.append(t2 - t0)
    if record:
        frames.append(env.render(frame_hw))
    row = {"episode": ep["episode"], "condition": ep["condition"], "cube_xy": ep["cube_xy"], "start_hash": start,
           **env.summary(), "error": error, "wall_s": time.perf_counter() - wall, "infer_s": infer,
           "loop_s": loop, "render_s": rend}
    return row, frames, tr


def warmup(runner, hw, n=10):
    for _ in range(n):
        runner.reset()
        runner.act({"image": np.zeros((*hw, 3), np.uint8), "state": np.zeros(8, np.float32)})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    runner.reset()
