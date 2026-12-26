import numpy as np
import pytest

from manipai.data import audit, chunk_index, collect
from manipai.manifest import sample_episode


def test_chunk_index_masks_padding():
    ep = np.array([0, 0, 0, 1, 1])
    idx, pad = chunk_index(ep, 3)
    assert idx.tolist() == [[0, 1, 2], [1, 2, 2], [2, 2, 2], [3, 4, 4], [4, 4, 4]]
    assert pad.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 0, 1], [0, 1, 1]]


@pytest.mark.slow
def test_collect_audit_and_replay(cfg, tmp_path):
    """Tiny generated fixture: two episodes written, read back, audited and replayed."""
    eps = [sample_episode(cfg, "train", 9000 + i) for i in range(2)]
    info = collect(cfg, eps, tmp_path / "d", "fixture")
    assert info["accepted"] == 2
    rep = audit(tmp_path / "d", cfg, replays=2)
    assert rep["passed"], rep
    with pytest.raises(FileExistsError):
        collect(cfg, eps, tmp_path / "d", "fixture")
