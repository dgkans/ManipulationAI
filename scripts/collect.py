"""python scripts/collect.py SPLIT COUNT OUT_NAME: collect demonstrations for a manifest split and audit them."""
import json
import sys

from manipai.config import ROOT, load_config
from manipai.data import audit, collect
from manipai.manifest import load_manifest

split, n, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if split.startswith("test"):
    sys.exit("test layouts are for frozen evaluation only")
cfg = load_config()
info = collect(cfg, load_manifest(ROOT / "configs/manifest.json")["splits"][split][:n], ROOT / "data" / name, name)
info.pop("config")
rep = audit(ROOT / "data" / name, cfg)
print(json.dumps({"info": info, "audit": rep}, indent=1))
sys.exit(not rep["passed"])
