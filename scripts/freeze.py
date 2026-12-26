"""scripts/freeze.py OUT.json: hash code, config, splits, dependencies and the selected checkpoints before the held-out run."""
import sys

from manipai.config import load_config
from manipai.evaluate import freeze

P = {"bc": {"path": "runs/bc_s0/step005000.pt", "prefix": None}, "act": {"path": "runs/act_s0/last.pt", "prefix": 20},
     "bc_s1": {"path": "runs/bc_s1/step005000.pt", "prefix": None}, "act_s1": {"path": "runs/act_s1/last.pt", "prefix": 20}}
freeze(load_config(), P, ["test_id", "test_position", "test_color"], sys.argv[1])
print("frozen", sys.argv[1])
