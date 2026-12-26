import json

import numpy as np
import pytest

from manipai.manifest import SPLITS, build_manifest, load_manifest, save_manifest

COUNTS = {s: 15 for s in SPLITS}


def test_no_leakage(cfg):
    m = build_manifest(cfg, COUNTS)["splits"]
    seeds = [e["seed"] for v in m.values() for e in v]
    assert len(set(seeds)) == len(seeds)
    xy = np.array([e["cube_xy"] for v in m.values() for e in v])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(len(xy))
    assert d.min() >= cfg["splits"]["min_layout_gap"]


def test_conditions(cfg):
    m = build_manifest(cfg, COUNTS)["splits"]
    y = lambda s: [e["cube_xy"][1] for e in m[s]]
    assert max(y("train")) < min(y("test_position"))
    assert {tuple(e["rgba"]) for e in m["train"]}.isdisjoint({tuple(e["rgba"]) for e in m["test_color"]})
    assert max(y("test_color")) <= cfg["splits"]["id_y"][1]


def test_tampering_detected(cfg, tmp_path):
    m = build_manifest(cfg, COUNTS)
    save_manifest(m, tmp_path / "m.json")
    assert load_manifest(tmp_path / "m.json")["hashes"] == m["hashes"]
    m["splits"]["test_id"][0]["cube_yaw"] += 0.01
    (tmp_path / "bad.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        load_manifest(tmp_path / "bad.json")
    with pytest.raises(FileExistsError):
        save_manifest(m, tmp_path / "m.json")
