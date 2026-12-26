"""Pick-and-place environment. Policy observations: RGB and 8 proprioceptive values only.

action[0:7] absolute joint position targets (rad); action[7] gripper opening command in [0, 1] (1 = open, 80 mm).
The applied command is clipped to joint limits and a per-step rate limit, then ramped linearly over the substeps.
"""
import mujoco
import numpy as np

from .scene import HOME, build_model

STATE_NAMES = [f"joint{i}" for i in range(1, 8)] + ["gripper_opening"]
ACTION_NAMES = [f"joint{i}_target" for i in range(1, 8)] + ["gripper_command"]


class PickPlaceEnv:
    def __init__(self, cfg, render=True):
        self.cfg, self.e, self.s = cfg, cfg["env"], cfg["success"]
        self.m = build_model(cfg)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.substeps = round(self.e["control_dt"] / self.e["physics_dt"])
        self.max_steps = round(self.e["deadline_s"] / self.e["control_dt"])
        self.low = np.append(m.actuator_ctrlrange[:7, 0], 0.0)
        self.high = np.append(m.actuator_ctrlrange[:7, 1], 1.0)
        gid = lambda n: m.geom(n).id
        body = lambda n: m.body(n).id
        self.cube_g = gid("cube")
        self.cube_b = body("cube")
        self.cube_q = m.jnt_qposadr[m.joint("cube_free").id]
        self.cube_v = m.jnt_dofadr[m.joint("cube_free").id]
        self.tcp = m.site("tcp").id
        self.finger = {body("left_finger"): 0, body("right_finger"): 1}
        self.env_g = {gid("table")} | {gid(f"bin_{n}") for n in ("floor", "px", "nx", "py", "ny")}
        self.robot_b = set(range(body("link0"), body("right_finger") + 1))
        self.static_ok = {body("link0")}  # base is mounted on the table
        self._r = {}
        self.render_enabled = render

    # ---- observation and rendering
    def render(self, hw=None):
        hw = tuple(hw or self.e["image_hw"])
        if hw not in self._r:
            self._r[hw] = mujoco.Renderer(self.m, *hw)
        self._r[hw].update_scene(self.d, camera="fixed")
        return self._r[hw].render().copy()

    def state(self):
        q = self.d.qpos
        return np.append(q[:7], (q[7] + q[8]) / 0.08).astype(np.float32)

    def obs(self):
        o = {"state": self.state()}
        if self.render_enabled:
            o["image"] = self.render()
        return o

    # ---- privileged quantities: expert, scoring and the evaluation channel only
    def cube_pose(self):
        return self.d.qpos[self.cube_q:self.cube_q + 7].copy()

    def tcp_pos(self):
        return self.d.site_xpos[self.tcp].copy()

    def _corners(self):
        s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * self.e["cube_half"]
        return self.d.xpos[self.cube_b] + s @ self.d.xmat[self.cube_b].reshape(3, 3).T

    def contained(self):
        c = self._corners()
        inside = np.abs(c[:, :2] - self.e["bin_center"]).max() <= self.e["bin_inner_half"] + 1e-3
        return bool(inside and c[:, 2].max() <= self.e["bin_wall_h"] + 1e-3)

    def _contacts(self):
        """-> (left finger on cube, right finger on cube, any robot on cube, set of forbidden body names)."""
        left = right = robot = False
        forbidden = set()
        for g1, g2 in self.d.contact.geom[: self.d.ncon]:
            for a, b in ((g1, g2), (g2, g1)):
                ba = self.m.geom_bodyid[a]
                if ba not in self.robot_b:
                    continue
                if b == self.cube_g:
                    robot = True
                    left |= self.finger.get(ba) == 0
                    right |= self.finger.get(ba) == 1
                elif b in self.env_g and ba not in self.static_ok:
                    forbidden.add(f"{self.m.body(ba).name}:{self.m.geom(b).name}")
        return left, right, robot, forbidden

    # ---- episode
    def reset(self, ep):
        """ep: manifest entry with cube_xy, cube_yaw, start_q_noise and rgba."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        self.cmd = np.append(HOME + np.asarray(ep["start_q_noise"]), 1.0)
        d.qpos[:7], d.qpos[7:9] = self.cmd[:7], 0.04
        yaw = ep["cube_yaw"]
        d.qpos[self.cube_q:self.cube_q + 7] = [*ep["cube_xy"], self.e["cube_half"], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        m.geom_rgba[self.cube_g] = ep["rgba"]
        d.ctrl[:7], d.ctrl[7] = self.cmd[:7], 255
        mujoco.mj_forward(m, d)
        self.t = 0
        self.start_xy = np.array(ep["cube_xy"])
        self.ev = {k: None for k in ("reach", "grasp", "lift", "drop", "release", "success")}
        self.forbidden, self.clipped, self.min_tcp, self.pushed, self.settled = {}, 0, np.inf, 0.0, 0.0
        self.held = self.touch = False
        return self.obs()

    def bound(self, action):
        a = np.asarray(action, float)
        if a.shape != (8,):
            raise ValueError(f"action shape {a.shape}, expected (8,)")
        if not np.isfinite(a).all():
            raise ValueError("non-finite action")
        b = np.clip(a, self.low, self.high)
        step = self.e["max_joint_step"]
        b[:7] = np.clip(b[:7], self.cmd[:7] - step, self.cmd[:7] + step)
        return b

    def _track(self):
        left, right, touch, forb = self._contacts()
        now, ev = float(self.d.time), self.ev
        for f in forb:
            self.forbidden.setdefault(f, now)
        cube = self.d.xpos[self.cube_b]
        dist = float(np.linalg.norm(self.d.site_xpos[self.tcp] - cube))
        self.min_tcp = min(self.min_tcp, dist)

        def mark(k, cond):
            if cond and ev[k] is None:
                ev[k] = now
        both = left and right
        mark("reach", dist < 0.025 or both)
        mark("grasp", both)
        if ev["grasp"] is None:
            self.pushed = max(self.pushed, float(np.linalg.norm(cube[:2] - self.start_xy)))
        low = self._corners()[:, 2].min()
        mark("lift", both and low > self.s["lift_height"])
        if ev["lift"] is not None and not touch and self.touch:
            over = np.abs(cube[:2] - self.e["bin_center"]).max() < self.e["bin_inner_half"]
            mark("release" if over else "drop", True)
        self.held, self.touch = both, touch
        v = np.linalg.norm(self.d.qvel[self.cube_v:self.cube_v + 3])
        ok = (ev["lift"] is not None and not touch and v < self.s["settle_speed"]
              and dist > self.s["gripper_clear"] and self.contained())
        self.settled = self.settled + self.e["physics_dt"] * self.e["contact_every"] if ok else 0.0
        mark("success", self.settled >= self.s["settle_s"])

    def step(self, action):
        b = self.bound(action)
        self.clipped += int(np.abs(b - action).max() > 1e-6)
        prev = self.cmd
        for i in range(self.substeps):
            c = prev + (b - prev) * (i + 1) / self.substeps
            self.d.ctrl[:7] = c[:7]
            self.d.ctrl[7] = b[7] * 255
            mujoco.mj_step(self.m, self.d)
            if (i + 1) % self.e["contact_every"] == 0:
                self._track()
        self.cmd, self.t = b, self.t + 1
        return b

    @property
    def success(self):
        return self.ev["success"] is not None

    @property
    def done(self):
        return self.success or self.t >= self.max_steps

    def outcome(self):
        """One mutually exclusive label: the earliest stage that was not completed."""
        ev = self.ev
        if self.success:
            return "success"
        if ev["reach"] is None and ev["grasp"] is None:
            return "no_reach"
        if ev["grasp"] is None:
            return "grasp_miss"
        if ev["lift"] is None:
            return "no_lift"
        if self.touch:
            return "timeout_holding"
        if ev["drop"] is not None and not self.contained():
            return "drop"
        return "unsettled_in_bin" if self.contained() else "wrong_placement"

    def summary(self):
        return {"success": self.success, "outcome": self.outcome(), "events": dict(self.ev), "steps": self.t,
                "sim_time": self.t * self.e["control_dt"], "timeout": not self.success and self.t >= self.max_steps,
                "forbidden": dict(self.forbidden), "clipped_steps": self.clipped, "min_tcp_cube": self.min_tcp,
                "pushed_before_grasp": self.pushed, "final_cube": self.cube_pose().tolist()}
