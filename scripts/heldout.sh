#!/usr/bin/env bash
# Freeze, then run every policy once on the held-out splits. At most three processes at a time (memory).
set -eo pipefail
cd "$(dirname "$0")/.."
F=results/freeze.json; O=runs/heldout; T="test_id test_position test_color"
mkdir "$O"
python scripts/freeze.py $F
ev() { python scripts/evaluate.py "$1" "$2" "$O/$1.jsonl" --splits $T --freeze $F "${@:3}" > "$O/$1.log" 2>&1 || echo "$1 FAILED"; }
ev act runs/act_s0/last.pt --prefix 20 & ev bc runs/bc_s0/step005000.pt & ev expert expert & wait
ev act_s1 runs/act_s1/last.pt --prefix 20 & ev bc_s1 runs/bc_s1/step005000.pt & wait
tail -qn3 $O/*.log
wc -l $O/*.jsonl
