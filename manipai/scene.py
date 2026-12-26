"""Tabletop scene built around the pinned MuJoCo Menagerie Panda (assets/franka_emika_panda, Apache-2.0)."""
import mujoco
import numpy as np

from .config import ROOT

HOME = np.array([0.0, -0.25, 0.0, -2.25, 0.0, 2.0, 0.7853])


def look_at(pos, target):
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    return np.concatenate([x, np.cross(z, x)])


def build_model(cfg):
    e = cfg["env"]
    s = mujoco.MjSpec.from_file(str(ROOT / "assets/franka_emika_panda/panda.xml"))
    s.option.timestep = e["physics_dt"]
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    for k in list(s.keys):
        s.delete(k)
    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 1.0  # the real Panda controller compensates gravity
    # Stock gripper servo gives ~1 N at a 4 cm cube. Ten times the gain gives ~10 N (real hand: up to 70 N).
    g = s.actuator("actuator8")
    gain, bias = np.array(g.gainprm), np.array(g.biasprm)
    g.gainprm, g.biasprm = gain * 10, bias * 10
    s.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.004, 0.004, 0.004], group=4)

    w = s.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    w.add_geom(name="table", type=box, size=[0.5, 0.6, 0.02], pos=[0.45, 0, -0.02], rgba=[0.72, 0.66, 0.57, 1])
    bx, by = e["bin_center"]
    h, t, z = e["bin_inner_half"], e["bin_wall_t"], e["bin_wall_h"] / 2
    grey = [0.25, 0.45, 0.30, 1]
    w.add_geom(name="bin_floor", type=box, size=[h, h, 0.001], pos=[bx, by, 0.001], rgba=[0.45, 0.65, 0.48, 1])
    for n, dx, dy, sx, sy in [("px", h + t / 2, 0, t / 2, h + t), ("nx", -h - t / 2, 0, t / 2, h + t),
                              ("py", 0, h + t / 2, h, t / 2), ("ny", 0, -h - t / 2, h, t / 2)]:
        w.add_geom(name=f"bin_{n}", type=box, size=[sx, sy, z], pos=[bx + dx, by + dy, z], rgba=grey)
    c = w.add_body(name="cube", pos=[0.5, 0.1, e["cube_half"]])
    c.add_freejoint(name="cube_free")
    c.add_geom(name="cube", type=box, size=[e["cube_half"]] * 3, mass=e["cube_mass"], rgba=[0.85, 0.1, 0.1, 1],
               friction=[1.0, 0.01, 0.001], condim=4)
    w.add_camera(name="fixed", pos=e["camera_pos"], xyaxes=look_at(e["camera_pos"], e["camera_target"]),
                 fovy=e["camera_fovy"])
    w.add_light(pos=[0.6, 0.6, 1.8], dir=[-0.1, -0.35, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    w.add_light(pos=[1.0, -0.8, 1.6], dir=[-0.4, 0.5, -1], diffuse=[0.25, 0.25, 0.25], castshadow=False)
    s.visual.headlight.ambient = [0.3, 0.3, 0.3]
    s.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
    return s.compile()
