import pytest

from manipai.evaluate import MANIFEST, paired, run_eval, wilson


def test_wilson_known_values():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson(0, 30)[0] == 0 and wilson(30, 30)[1] == pytest.approx(1)


def test_paired():
    a, b = {1: True, 2: True, 3: False, 4: True}, {1: True, 2: False, 3: False, 4: False}
    r = paired(a, b)
    assert (r["wins"], r["losses"], r["both"], r["neither"]) == (2, 0, 1, 1) and r["mcnemar_p"] == 0.5
    with pytest.raises(ValueError):
        paired(a, {1: True})


def test_heldout_split_requires_freeze(cfg, tmp_path):
    assert MANIFEST.exists()
    with pytest.raises(RuntimeError):
        run_eval(cfg, "expert", None, ["test_id"], tmp_path / "r.jsonl")
