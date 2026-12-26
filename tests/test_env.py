import numpy as np
import pytest

from manipai.expert import Expert
from manipai.manifest import sample_episode


def run(env, ep, **kw):
    env.reset(ep)
    x = Expert(env, **kw)
    x.reset()
    while not env.done:
        env.step(x.act())
    return env.summary()


@pytest.fixture
def ep(cfg):
    return sample_episode(cfg, "dev_id", 900)


def test_expert_succeeds(env, cfg):
    for i, s in enumerate(["dev_id", "dev_position", "dev_color"]):
        r = run(env, sample_episode(cfg, s, 900 + i))
        assert r["success"] and not r["forbidden"], r
        e = r["events"]
        assert e["reach"] <= e["grasp"] < e["lift"] < e["release"] < e["success"]


def test_grasp_miss(env, ep):
    r = run(env, ep, grasp_offset=(0, 0, 0.06))
    assert r["outcome"] in ("no_reach", "grasp_miss") and r["events"]["lift"] is None and r["timeout"]


def test_empty_gripper(env, ep):
    r = run(env, ep, never_close=True)
    assert not r["success"] and r["events"]["lift"] is None


def test_drop_in_transit(env, ep):
    r = run(env, ep, open_at="transfer")
    assert r["events"]["lift"] and r["events"]["drop"] and r["outcome"] == "drop"


def test_release_outside_bin(env, ep):
    r = run(env, ep, release_offset=(0.0, 0.14))
    assert r["events"]["lift"] and not r["success"] and r["outcome"] in ("drop", "wrong_placement")


def test_accidental_push(env, ep):
    r = run(env, ep, grasp_offset=(0.045, 0.0, 0))
    assert not r["success"] and (r["pushed_before_grasp"] > 0.005 or r["events"]["grasp"] is None)


def test_cube_only_moves_by_contact(env, ep):
    env.reset(ep)
    start = env.cube_pose()
    for _ in range(20):
        env.step(env.cmd)
    assert np.abs(env.cube_pose()[:3] - start[:3]).max() < 1e-3
    assert env.m.neq == 1  # only the finger coupling: no weld to the cube


def test_placing_cube_in_bin_without_lift_is_not_success(env, ep, cfg):
    env.reset({**ep, "cube_xy": cfg["env"]["bin_center"]})
    for _ in range(20):
        env.step(env.cmd)
    assert not env.success


def test_action_bounds(env, ep):
    env.reset(ep)
    b = env.bound(np.full(8, 50.0))
    assert (b <= env.high).all() and np.abs(b[:7] - env.cmd[:7]).max() <= env.e["max_joint_step"] + 1e-9
    for bad in (np.full(8, np.nan), np.zeros(7)):
        with pytest.raises(ValueError):
            env.bound(bad)


def test_command_tracking(env, ep):
    env.reset(ep)
    target = env.cmd.copy()
    target[:7] += 0.1
    for _ in range(10):
        env.step(target)
    assert np.abs(env.d.qpos[:7] - target[:7]).max() < 0.01


def test_reset_is_deterministic(env, ep):
    a = run(env, ep)
    assert a == run(env, ep)
