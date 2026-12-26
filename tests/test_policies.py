"""CPU checks with small random-weight networks and a synthetic observation; no downloads."""
import numpy as np
import pytest
import torch

from manipai.data import IMG
from manipai.policies import ACTION, STATE, PolicyRunner, build

P = {"pretrained": None, "lr": 1e-4, "lr_backbone": 1e-5, "weight_decay": 0, "dropout": 0.1, "chunk": 6, "prefix": 3,
     "dim_model": 32, "n_heads": 2, "dim_ff": 64, "enc_layers": 1, "vae_layers": 1, "kl_weight": 10.0, "hidden": 32}
HW = (64, 64)


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    torch.set_num_threads(2)


def stats():
    s = {IMG: {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)}}
    for k in (STATE, ACTION):
        s[k] = {"mean": torch.arange(8.0), "std": torch.full((8,), 0.5)}
    return s


@pytest.fixture(params=["act", "bc", "state_only"])
def ckpt(request, tmp_path):
    p = {**P, "kind": request.param}
    torch.manual_seed(0)
    policy, _, _ = build(p, HW, stats(), "cpu")
    torch.save({"model": policy.state_dict(), "stats": stats(), "hw": HW, "policy": p}, tmp_path / "c.pt")
    return request.param, tmp_path / "c.pt"


def obs(seed=0):
    r = np.random.default_rng(seed)
    return {"image": r.integers(0, 255, (*HW, 3), dtype=np.uint8), "state": r.normal(size=8).astype(np.float32)}


def test_reload_gives_same_action(ckpt):
    a, b = (PolicyRunner(ckpt[1], "cpu").act(obs()) for _ in range(2))
    assert a.shape == (8,) and np.allclose(a, b, atol=1e-6)


def test_train_and_rollout_preprocessing_agree(ckpt):
    r, o = PolicyRunner(ckpt[1], "cpu"), obs()
    img = torch.from_numpy(o["image"].transpose(2, 0, 1)[None].copy()).float() / 255  # as in train.Data.batch
    b = r.pre({IMG: img, STATE: torch.from_numpy(o["state"][None]), ACTION: torch.zeros(1, 6, 8),
               "action_is_pad": torch.zeros(1, 6, dtype=torch.bool)})
    c = r.batch(o)
    assert torch.equal(b[IMG], c[IMG]) and torch.equal(b[STATE], c[STATE])
    assert torch.allclose(b[ACTION][0, 0], (0 - torch.arange(8.0)) / 0.5, atol=1e-4)
    assert torch.allclose(r.post(b[ACTION][:, 0]), torch.zeros(1, 8), atol=1e-4)


def test_vision_dependence(ckpt):
    kind, path = ckpt
    a, b = obs(0), obs(0)
    b["image"] = obs(1)["image"]
    out = []
    for o in (a, b):
        r = PolicyRunner(path, "cpu")
        out.append(r.act(o))
    assert np.allclose(*out) == (kind == "state_only")


def test_bad_observations_rejected(ckpt):
    r = PolicyRunner(ckpt[1], "cpu")
    for bad in ({"state": obs()["state"]}, {"image": obs()["image"]}, {**obs(), "image": obs()["image"][:32]}):
        with pytest.raises(ValueError):
            r.act(bad)


def test_gradients_finite_and_nonzero(ckpt):
    p = {**P, "kind": ckpt[0]}
    policy, pre, _ = build(p, HW, stats(), "cpu")
    policy.train()
    loss, _ = policy(pre({IMG: torch.rand(2, 3, *HW), STATE: torch.rand(2, 8), ACTION: torch.rand(2, 6, 8),
                          "action_is_pad": torch.zeros(2, 6, dtype=torch.bool)}))
    loss.backward()
    g = [q.grad for q in policy.parameters() if q.grad is not None]
    assert all(torch.isfinite(x).all() for x in g) and sum(x.abs().sum() for x in g) > 0


def test_act_queue_reset(tmp_path):
    p = {**P, "kind": "act"}
    policy, _, _ = build(p, HW, stats(), "cpu")
    torch.save({"model": policy.state_dict(), "stats": stats(), "hw": HW, "policy": p}, tmp_path / "c.pt")
    r = PolicyRunner(tmp_path / "c.pt", "cpu")
    first = r.act(obs(0))
    assert len(r.policy._action_queue) == 2 and not r.queries_policy()
    r.reset()
    assert r.queries_policy() and np.allclose(r.act(obs(0)), first, atol=1e-6)
    assert np.allclose(r.act_chunk(obs(0), 3)[0], first, atol=1e-5)


def test_nan_policy_is_reported(ckpt):
    r = PolicyRunner(ckpt[1], "cpu")
    with torch.no_grad():
        for q in r.policy.parameters():
            q.fill_(float("nan"))
    with pytest.raises(ValueError):
        r.act(obs())
