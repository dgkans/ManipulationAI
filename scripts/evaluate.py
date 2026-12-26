"""Evaluate one policy: scripts/evaluate.py NAME CHECKPOINT|expert OUT --splits dev_id ... [--prefix N] [--count N]"""
import argparse

from manipai.config import load_config
from manipai.evaluate import read_rows, run_eval, summarise

a = argparse.ArgumentParser()
a.add_argument("name"), a.add_argument("path"), a.add_argument("out")
a.add_argument("--splits", nargs="+", required=True)
a.add_argument("--prefix", type=int), a.add_argument("--count", type=int)
a.add_argument("--image-mode", default="normal", choices=["normal", "blank", "swapped"])
a.add_argument("--freeze")
a = a.parse_args()
run_eval(load_config(), a.name, None if a.path == "expert" else a.path, a.splits, a.out, a.count, a.prefix,
         a.image_mode, a.freeze)
rows = read_rows([a.out])
for s in a.splits:
    r = summarise([x for x in rows if x["split"] == s])
    print(a.name, s, a.prefix, a.image_mode, f"{r['success']}/{r['n']}", r["outcomes"], "infer", r["infer_ms_p50_p95"],
          "loop", r["loop_ms_p50_p95"], flush=True)
