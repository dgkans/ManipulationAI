import sys

import pytest

from manipai.config import ROOT

sys.path.insert(0, str(ROOT / "ros/adapter"))
from guard import ChunkGuard, ObservationGuard  # noqa: E402

S = 1_000_000_000


def chunk(g, **k):
    a = dict(episode=1, seq=0, stamp_ns=5 * S, expiry_ns=6 * S, now_ns=5 * S, width=2, commands=[0.0, 0.5])
    return g.check(**{**a, **k})


@pytest.mark.parametrize("change,why", [
    ({}, "ok"), ({"now_ns": 6 * S}, "expired"), ({"episode": 2}, "wrong_episode"), ({"now_ns": 0}, "clock_reset"),
    ({"commands": [float("nan"), 0.0]}, "non_finite"), ({"commands": [0.0, 1.5]}, "out_of_bounds"),
    ({"commands": [0.0]}, "bad_shape"), ({"commands": []}, "bad_shape")])
def test_chunk_rules(change, why):
    g = ChunkGuard([-1, 0], [1, 1])
    g.reset(1)
    assert chunk(g, **change) == why


def test_chunk_order_and_reset():
    g = ChunkGuard([-1, 0], [1, 1])
    g.reset(1)
    assert [chunk(g, seq=s) for s in (0, 2, 1, 2, 3)] == ["ok", "ok", "out_of_order", "out_of_order", "ok"]
    g.reset(2)
    assert chunk(g, episode=1, seq=9) == "wrong_episode" and chunk(g, episode=2, seq=0) == "ok"


def test_observation_rules():
    g = ObservationGuard()
    assert g.check(S, S, S) == "ok"
    assert g.check(S, S, S) == "repeated_or_out_of_order"
    assert g.check(2 * S, 2 * S, 3 * S) == "stale_image"
    assert g.check(3 * S, 2 * S, 3 * S) == "unsynchronised"
    assert g.check(4 * S, 4 * S, 3 * S) == "clock_reset"
    g.reset()
    assert g.check(0, 0, 0) == "ok"
