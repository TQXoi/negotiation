#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PY_BIN="${NEGOTIATION_PYTHON:-/work5/qixint/miniconda3/envs/research/bin/python}"
OUT_ROOT="${NEGOTIATION_RUN_ROOT:-$ROOT_DIR/runs/agenticpay/formal_seeded_20260915}"
SEEDS="${NEGOTIATION_FORMAL_SEEDS:-20260915 20260916 20260917}"
SCHEDULER_SESSION="${NEGOTIATION_SCHEDULER_SESSION:-agenticpay_formal_seeded_20260915}"
export PYTHONPATH="$ROOT_DIR/NegotiationArena:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

while true; do
  "$PY_BIN" -m tools.report_agenticpay_formal_matrix "$OUT_ROOT" \
    --seeds "${SEEDS// /,}" --output "$OUT_ROOT/live_report.md" >/dev/null
  if "$PY_BIN" - "$OUT_ROOT" $SEEDS <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); seeds=[int(s) for s in sys.argv[2:]]
for seed in seeds:
 for population, required in (
  ('all_buyers', {'smoke_task5','family29','all116','all231'}),
  ('focal_buyer1', {'focal116'}),
 ):
  path=root/f'seed_{seed}'/population/'stage_history.jsonl'
  if not path.exists(): raise SystemExit(1)
  stages={json.loads(line)['stage'] for line in path.read_text(encoding='utf-8').splitlines()
          if line and json.loads(line).get('status')=='complete'}
  if not required.issubset(stages): raise SystemExit(1)
PY
  then
    cp "$OUT_ROOT/live_report.md" "$OUT_ROOT/final_report.md"
    exit 0
  fi
  if ! tmux has-session -t "$SCHEDULER_SESSION" 2>/dev/null; then
    echo "scheduler session ended before all strict-audited stages completed" >"$OUT_ROOT/incomplete_scheduler_status.txt"
    exit 1
  fi
  sleep 60
done
