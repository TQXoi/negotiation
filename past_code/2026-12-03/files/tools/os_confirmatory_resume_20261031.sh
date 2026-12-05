#!/usr/bin/env bash
# Resume the 2026-10-29 confirmatory study after the 10-30 interruption.
# Uses the unchanged driver; only infrastructure differs (30B on GPU4,5 TP=2, 4B on GPU6).
# Does not rewrite source_manifest/source_snapshot; checks them before every phase.
# Usage: setsid nohup tools/os_confirmatory_resume_20261031.sh PID30 PID4 > runs/.../resume_20261031.log 2>&1 &
set -uo pipefail
ROOT=/work5/qixint/negotiation_final; OUT=$ROOT/runs/os_confirmatory_20261029
PY=/work5/qixint/miniconda3/envs/research/bin/python
PID30=$1; PID4=$2
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/bpg-matplotlib

state() {  # stage [extra json fields]
  printf '{"stage":"%s","updated_utc":"%s","supervisor_pid":%s,"server_pids":{"q30_tp2_gpu45":%s,"q4_gpu6":%s}%s}\n' \
    "$1" "$(date -u +%FT%TZ)" $$ "$PID30" "$PID4" "${2:-}" > "$OUT/resume_status.tmp"
  mv "$OUT/resume_status.tmp" "$OUT/resume_status_20261031.json"; echo "[$(date -u +%FT%TZ)] $1 ${2:-}"
}
fail() { state failed ",\"error\":\"$1\""; $PY tools/os_confirmatory_analyze_20261029.py >> "$OUT/analysis.log" 2>&1; exit 1; }
check_sources() {
  $PY - <<'EOF' || fail "source manifest mismatch"
import json,hashlib,sys
from pathlib import Path
m=json.load(open('runs/os_confirmatory_20261029/source_manifest.json'))
bad=[k for k,v in m.items() if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=v]
sys.exit(1 if bad else 0)
EOF
}
check_model() {  # port expected_id pid
  kill -0 "$3" 2>/dev/null || fail "server pid $3 not alive"
  curl -s -m 10 "http://127.0.0.1:$1/v1/models" | grep -q "\"id\":\"$2\"" || fail "port $1 does not serve $2"
}

state resume_started
check_sources; check_model 8017 Qwen3-30B-A3B-Instruct-2507-base "$PID30"
state seller_shift_q30_cunning
$PY tools/os_confirmatory_20261029.py --phase seller_shift --profile q30_cunning \
  --out runs/os_confirmatory_20261029/seller_shift_q30_cunning >> "$OUT/seller_shift_q30_cunning.log" 2>&1 \
  || fail "cunning driver exited nonzero"
$PY tools/os_confirmatory_analyze_20261029.py >> "$OUT/analysis.log" 2>&1

ARGS=(--phase seller_shift --profile q4_brainstorm --seller-url http://127.0.0.1:8018/v1 --seller-model Qwen3-4B-no-thinking)
check_sources; check_model 8017 Qwen3-30B-A3B-Instruct-2507-base "$PID30"; check_model 8018 Qwen3-4B-no-thinking "$PID4"
state smoke_4b
$PY tools/os_confirmatory_20261029.py "${ARGS[@]}" --smoke --seed 202610280 --workers 6 \
  --out runs/os_confirmatory_20261029/smoke_q4 >> "$OUT/smoke_q4.log" 2>&1 || fail "4B smoke exited nonzero"
$PY - <<'EOF' || fail "4B smoke validation failed"
import json,sys
from pathlib import Path
fs=[f for f in Path('runs/os_confirmatory_20261029/smoke_q4').glob('*.jsonl') if f.name!='bpg_cache.jsonl' and '.partial.' not in f.name]
ok=len(fs)==6 and all(len(r)==2 and not any(z.get('error') for z in r) for r in ([json.loads(l) for l in f.read_text().splitlines()] for f in fs))
sys.exit(0 if ok else 1)
EOF

check_sources; check_model 8017 Qwen3-30B-A3B-Instruct-2507-base "$PID30"; check_model 8018 Qwen3-4B-no-thinking "$PID4"
state seller_shift_q4_brainstorm
$PY tools/os_confirmatory_20261029.py "${ARGS[@]}" --out runs/os_confirmatory_20261029/seller_shift_q4_brainstorm \
  >> "$OUT/seller_shift_q4_brainstorm.log" 2>&1 || fail "4B driver exited nonzero"
$PY tools/os_confirmatory_analyze_20261029.py >> "$OUT/analysis.log" 2>&1
done_n=$($PY -c "import json;a=json.load(open('$OUT/analysis.json'));print(a['completed_episodes'],a['complete'])")
state complete ",\"analysis\":\"$done_n\""
# Release only the servers this session started.
for p in "$PID30" "$PID4"; do
  grep -q vllm.entrypoints.openai.api_server "/proc/$p/cmdline" 2>/dev/null && kill "$p"
done
