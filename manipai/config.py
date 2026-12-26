import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "configs/default.yaml").read_text())


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_dir(path) -> Path:
    """Create a run directory and refuse to reuse one, so earlier runs are never overwritten."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} already exists; choose a new name")
    p.mkdir(parents=True)
    return p
