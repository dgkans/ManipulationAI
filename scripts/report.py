"""scripts/report.py OUT_DIR ROWS.jsonl...: tables, figures and a metrics file from frozen evaluation rows."""
import json
import sys

from manipai.config import ROOT, load_config
from manipai.evaluate import read_rows, summarise
from manipai.report import failure_bars, group, position_map, tables

out = ROOT / sys.argv[1]
out.mkdir(parents=True, exist_ok=True)
rows = read_rows(sys.argv[2:])
keep = [r for r in rows if r["policy"] in ("expert", "bc", "act", "bc_s1", "act_s1")]
(out / "tables.md").write_text(tables(keep))
(out / "metrics.json").write_text(json.dumps({f"{n}/{c}": summarise(r) for (n, c), r in group(rows).items()}, indent=1))
slim = [{k: v for k, v in r.items() if k not in ("infer_s", "loop_s", "render_s")} for r in rows]
(out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in slim) + "\n")
position_map(keep, load_config(), out / "positions.png")
failure_bars(keep, out / "outcomes.png")
print((out / "tables.md").read_text())
