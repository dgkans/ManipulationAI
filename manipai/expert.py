"""Scripted teacher. Uses privileged cube pose and bin position, and outputs the same bounded 8-D command."""
import mujoco
import numpy as np

STAGES = ("approach", "descend", "close", "lift", "transfer", "lower", "release", "retreat", "hold")


def solve_ik(m, data, site, q, pos, rot, iters=60):
    """Damped least squares on MuJoCo Jacobians, starting at q. Returns 7 joint angles."""
    q = np.array(q, float)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    lim = m.jnt_range[:7]
    for _ in range(iters):
        data.qpos[:7] = q
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        cur = data.site_xmat[site].reshape(3, 3)
        er = 0.5 * sum(np.cross(cur[:, i], rot[:, i]) for i in range(3))
        err = np.concatenate([pos - data.site_xpos[site], er])
        if np.abs(err).max() < 1e-4:
            break
        mujoco.mj_jacSite(m, data, jp, jr, site)
        J = np.vstack([jp, jr])[:, :7]
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err), lim[:, 0] + 0.01, lim[:, 1] - 0.01)
    return q


class Expert:
    speed = {"approach": 0.40, "descend": 0.22, "lift": 0.30, "transfer": 0.40, "lower": 0.25, "retreat": 0.30}

    def __init__(self, env, grasp_offset=(0.0, 0.0, 0.0), release_offset=(0.0, 0.0), never_close=False,
                 open_at=None):
        """The keyword arguments inject faults for tests of the scoring code."""
        self.env, self.off, self.rel = env, np.array(grasp_offset), np.array(release_offset)
        self.never_close, self.open_at = never_close, open_at
        self.ik = mujoco.MjData(env.m)

    def reset(self):
        self.i, self.n = 0, 0
        cube = self.env.cube_pose()
        yaw = 2 * np.arctan2(cube[6], cube[3])
        self.grasp = np.array([cube[0], cube[1], self.env.e["cube_half"]]) + self.off
        self.yaw = yaw
        self.set = self.env.tcp_pos()
        self.cur_yaw = 0.0
        self.q = self.env.cmd[:7].copy()
        self.log = [("approach", 0.0)]

    @property
    def stage(self):
        return STAGES[self.i]

    def _next(self):
        self.i, self.n = self.i + 1, 0
        self.log.append((self.stage, float(self.env.d.time)))

    def _goal(self):
        g, b = self.grasp, np.append(np.array(self.env.e["bin_center"]) + self.rel, 0)
        return {"approach": g + [0, 0, 0.10], "descend": g, "close": g, "lift": g + [0, 0, 0.16],
                "transfer": b + [0, 0, 0.18], "lower": b + [0, 0, 0.075], "release": b + [0, 0, 0.075],
                "retreat": b + [0, 0, 0.24], "hold": b + [0, 0, 0.24]}[self.stage]

    def act(self):
        dt = self.env.e["control_dt"]
        goal = self._goal()
        dist = np.linalg.norm(goal - self.set)
        near = np.linalg.norm(goal - self.env.tcp_pos())
        tol = {"descend": 0.004, "lower": 0.012}.get(self.stage, 0.02)
        if self.stage in ("close", "release"):
            if self.n >= (4 if self.stage == "close" else 3):
                self._next()
        elif self.stage != "hold" and dist < 1e-6 + tol and near < tol + 0.004:
            self._next()
        goal = self._goal()
        self.n += 1
        delta = goal - self.set
        dist = np.linalg.norm(delta)
        step = min(self.speed.get(self.stage, 0.2) * dt, dist)
        if dist > 1e-9:
            self.set = self.set + delta / dist * step
        want = self.yaw if self.i <= STAGES.index("lift") else 0.0
        self.cur_yaw += np.clip(want - self.cur_yaw, -0.08, 0.08)
        c, s = np.cos(self.cur_yaw), np.sin(self.cur_yaw)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])
        self.q = solve_ik(self.env.m, self.ik, self.env.tcp, self.q, self.set, rot)
        closed = STAGES.index("close") <= self.i < STAGES.index("release") and not self.never_close
        if self.open_at and self.stage == self.open_at:
            closed = False
        return np.append(self.q, 0.0 if closed else 1.0)
