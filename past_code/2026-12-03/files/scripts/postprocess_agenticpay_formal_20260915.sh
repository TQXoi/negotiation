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
  if test -f "$OUT_ROOT/final_report.md"; then
    echo "$(date -u +%FT%TZ) strict matrix report found; building final briefing"
    if "$PY_BIN" -m tools.build_agenticpay_final_briefing "$OUT_ROOT" \
      --seeds "${SEEDS// /,}" >"$OUT_ROOT/final_briefing_build.log" 2>&1; then
      cat "$OUT_ROOT/final_briefing_build.log"
      exit 0
    fi
    echo "final briefing build failed; inspect final_briefing_build.log" >"$OUT_ROOT/final_briefing_incomplete_status.txt"
    cat "$OUT_ROOT/final_briefing_build.log"
    exit 1
  fi
  if test -f "$OUT_ROOT/incomplete_scheduler_status.txt"; then
    echo "scheduler incomplete; final briefing not generated"
    exit 1
  fi
  if ! tmux has-session -t "$SCHEDULER_SESSION" 2>/dev/null; then
    echo "scheduler ended before strict completion; awaiting watcher diagnostic" \
      >"$OUT_ROOT/final_briefing_incomplete_status.txt"
    exit 1
  fi
  sleep 60
done
