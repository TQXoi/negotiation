#!/usr/bin/env bash
set -euo pipefail

# Incremental, resume-safe formal matrix. Each seed keeps one all-buyer JSONL;
# later suites extend the same frozen task/variant cells without rerunning them.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PY_BIN="${NEGOTIATION_PYTHON:-/work5/qixint/miniconda3/envs/research/bin/python}"
OUT_ROOT="${NEGOTIATION_RUN_ROOT:-$ROOT_DIR/runs/agenticpay/formal_seeded_20260915}"
MODEL_BASE_URL="${NEGOTIATION_MODEL_BASE_URL:-http://127.0.0.1:8002/v1}"
MODEL_ALIAS="${NEGOTIATION_MODEL_ALIAS:-Qwen3-30B-A3B-Instruct-2507-base}"
BUYER_SPEC="${NEGOTIATION_BUYER_SPEC:-openai@$MODEL_BASE_URL:$MODEL_ALIAS}"
SELLER_SPEC="${NEGOTIATION_SELLER_SPEC:-$BUYER_SPEC}"
SELLER_ALIAS="${NEGOTIATION_SELLER_ALIAS:-$MODEL_ALIAS}"
CHECKPOINT="${NEGOTIATION_AWR_CHECKPOINT:-/work5/qixint/universal_reward_research/iteration_011_reward_labeled_residual_training/results/awr_v3_reward_labeled/cross_environment_awr_checkpoint.json}"
SEEDS="${NEGOTIATION_FORMAL_SEEDS:-20260915 20260916 20260917}"
VARIANTS="direct_prompt,cot_prompt,full_framework,universal_framework_v60_resilient_multiseller_settlement"
FOCAL_VARIANTS="repo_native,$VARIANTS"
ALL116="only_multi_seller,multi_products_multi_seller,multi_buyer_multi_seller,multi_buyer_multi_products_multi_seller"
FOCAL116="only_multi_buyer,multi_buyer_multi_seller,multi_buyer_multi_products,multi_buyer_multi_products_multi_seller"
export PYTHONPATH="$ROOT_DIR/NegotiationArena:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
# The same local context policy applies to native sellers and every buyer
# variant.  The pre-seed audit exposed native 2048-token calls exceeding the
# server's 12288-token window; leave ample margin and retain prompt hashes.
export NEGOTIATION_MAX_CONTEXT_TOKENS="${NEGOTIATION_MAX_CONTEXT_TOKENS:-12288}"
export NEGOTIATION_MAX_OUTPUT_TOKENS="${NEGOTIATION_MAX_OUTPUT_TOKENS:-2048}"
export NEGOTIATION_CONTEXT_CHARS_PER_TOKEN="${NEGOTIATION_CONTEXT_CHARS_PER_TOKEN:-1.75}"
export NEGOTIATION_CONTEXT_SAFETY_MARGIN="${NEGOTIATION_CONTEXT_SAFETY_MARGIN:-2048}"
mkdir -p "$OUT_ROOT"
test -f "$CHECKPOINT"
sha256sum "$CHECKPOINT" >"$OUT_ROOT/checkpoint.sha256"
git rev-parse HEAD >"$OUT_ROOT/code_commit.txt"
git diff -- AgenticPay_Env/environment/all_tasks.py >"$OUT_ROOT/runner_worktree.patch"
sha256sum AgenticPay_Env/environment/all_tasks.py experiments/model_clients.py scripts/run_agenticpay_paired_20260915.sh tools/audit_agenticpay_formal.py >"$OUT_ROOT/code_files.sha256"

curl -fsS --max-time 5 "$MODEL_BASE_URL/models" >/dev/null

run_stage() {
  local stage="$1" seed="$2" out_dir="$3" suites="$4" variants="$5" expected="$6"
  shift 6
  mkdir -p "$out_dir"
  export NEGOTIATION_CONTEXT_AUDIT_JSONL="$out_dir/context_audit.jsonl"
  local attempt
  for attempt in 1 2 3; do
  "$PY_BIN" - "$out_dir/stage_history.jsonl" "$out_dir/task_results.jsonl" "$stage" "$seed" "$attempt" <<'PY'
import datetime,json,sys
try: prior=sum(bool(line.strip()) for line in open(sys.argv[2],encoding='utf-8'))
except FileNotFoundError: prior=0
with open(sys.argv[1],'a',encoding='utf-8') as handle:
 handle.write(json.dumps({'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          'stage':sys.argv[3],'seed':int(sys.argv[4]),
                          'request_seed_base':int(sys.argv[4]),'attempt':int(sys.argv[5]),
                          'status':'start_or_resume','prior_raw_rows':prior},ensure_ascii=False)+'\n')
PY
  if ! "$PY_BIN" -m AgenticPay_Env.eval \
    --suite agenticpay_all_tasks \
    --model "$BUYER_SPEC" --buyer-model "$BUYER_SPEC" --seller-model "$SELLER_SPEC" \
    --buyer-model-alias "$MODEL_ALIAS" --seller-model-alias "$SELLER_ALIAS" \
    --seller-variant native --max-new-tokens 1024 \
    --planner-checkpoint "$CHECKPOINT" \
    --agenticpay-task-suites "$suites" --buyer-variants "$variants" \
    --seed "$seed" --output-dir "$out_dir" "$@" \
    >>"$out_dir/${stage}.stdout.log" 2>&1; then
    echo "eval failed: stage=$stage seed=$seed attempt=$attempt" >>"$out_dir/${stage}.audit.log"
    continue
  fi
  local snapshot="$out_dir/${stage}.manifest.json"
  cp "$out_dir/agenticpay_all_tasks_config.json" "$snapshot"
  "$PY_BIN" - "$snapshot" "$expected" <<'PY'
import json, sys
manifest=json.load(open(sys.argv[1],encoding='utf-8'))
actual=int(manifest['num_tasks']); expected=int(sys.argv[2])
if actual != expected: raise SystemExit(f'manifest task count {actual} != {expected}')
PY
  if ! "$PY_BIN" -m tools.audit_agenticpay_formal "$out_dir" \
    --manifest "$snapshot" --output "$out_dir/${stage}.audit.json" --strict \
    >>"$out_dir/${stage}.audit.log" 2>&1; then
    echo "audit failed; resume: stage=$stage seed=$seed attempt=$attempt" >>"$out_dir/${stage}.audit.log"
    continue
  fi
  "$PY_BIN" - "$out_dir/stage_history.jsonl" "$stage" "$seed" "$snapshot" <<'PY'
import datetime,json,sys
with open(sys.argv[1],'a',encoding='utf-8') as handle:
 handle.write(json.dumps({'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          'stage':sys.argv[2],'seed':int(sys.argv[3]),
                          'manifest':sys.argv[4],'status':'complete'},ensure_ascii=False)+'\n')
PY
  return 0
  done
  echo "stage failed after three attempts: stage=$stage seed=$seed" >&2
  return 1
}

for seed in $SEEDS; do
  export NEGOTIATION_REQUEST_SEED_BASE="$seed"
  all_dir="$OUT_ROOT/seed_${seed}/all_buyers"
  focal_dir="$OUT_ROOT/seed_${seed}/focal_buyer1"
  run_stage smoke_task5 "$seed" "$all_dir" multi_products_multi_seller \
    universal_framework_v60_resilient_multiseller_settlement 1 --tasks Task5
  run_stage family29 "$seed" "$all_dir" multi_products_multi_seller "$VARIANTS" 29
  run_stage all116 "$seed" "$all_dir" "$ALL116" "$VARIANTS" 116
  run_stage all231 "$seed" "$all_dir" all "$VARIANTS" 231
  run_stage focal116 "$seed" "$focal_dir" "$FOCAL116" "$FOCAL_VARIANTS" 116 \
    --focal-buyer-index 1
done

for stage in family29 all116 all231 focal116; do
  "$PY_BIN" -m tools.analyze_agenticpay_formal_matrix "$OUT_ROOT" \
    --seeds "${SEEDS// /,}" --stage "$stage" \
    --output "$OUT_ROOT/${stage}.analysis.json" >/dev/null
done
