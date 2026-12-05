#!/usr/bin/env bash
# Drive the Opponent Simulation reproduction matrix from configs/os_reproduction.json.
# Credentials come from the environment only; this script never reads a key from the config.
set -euo pipefail

CONFIG="${CONFIG:-configs/os_reproduction.json}"
FOCAL_KEY="${FOCAL_KEY:-qwen3_coder_480b}"
MODE="${MODE:-pilot}"          # pilot | full
SETTING="${SETTING:-buyer}"
OUT_ROOT="${OUT_ROOT:-runs/negotiationarena/os_repro}"

[ -f "$CONFIG" ] || { echo "missing $CONFIG (copy configs/os_reproduction.example.json)"; exit 1; }
: "${OPENAI_API_KEY:?set OPENAI_API_KEY for the OpenAI-compatible focal endpoint}"
: "${GOOGLE_API_KEY:?set GOOGLE_API_KEY for the Gemini-2.5-Flash opponent}"

PY=/work5/qixint/miniconda3/envs/research/bin/python
read -r FOCAL OPPONENT RUNS EPS TURNS NCAND PMODE SEED ARMS <<EOF
$($PY - "$CONFIG" "$FOCAL_KEY" "$MODE" <<'PYEOF'
import json, sys
cfg=json.load(open(sys.argv[1])); key=sys.argv[2]; mode=sys.argv[3]
f=cfg["focal_candidates"][key]
p=cfg["protocol"]
if mode=="pilot":
    runs=cfg["pilot_first"]["runs"]; eps=cfg["pilot_first"]["episodes_per_run"]
    arms=cfg["pilot_first"]["arms"]
else:
    runs=p["runs"]; eps=p["episodes_per_run"]
    arms=[a["method"] for a in cfg["arms"]]
print(f["model_spec"], cfg["opponent"]["model_spec"], runs, eps,
      p["max_turns"], p["candidate_count"], p["protocol_mode"], p["seed"], ",".join(arms))
PYEOF
)
EOF

echo "focal=$FOCAL  opponent=$OPPONENT  runs=$RUNS  episodes=$EPS  arms=$ARMS"
for METHOD in ${ARMS//,/ }; do
  OUT="$OUT_ROOT/${FOCAL_KEY}/${SETTING}/${METHOD}"
  echo "=== $METHOD -> $OUT"
  PYTHONPATH="$PWD/NegotiationArena:$PWD" "$PY" \
    NegotiationArena/arena_integration/run_opponent_simulation_setting.py \
    --method "$METHOD" --setting "$SETTING" \
    --runs "$RUNS" --episodes-per-run "$EPS" --max-turns "$TURNS" \
    --candidate-count "$NCAND" --protocol-mode "$PMODE" --seed "$SEED" \
    --focal-policy auto \
    --model "${FOCAL#*:}" --base-url "$(echo "$FOCAL" | sed 's/^openai@//; s/:[^:]*$//')" \
    --opponent-model "$OPPONENT" \
    --resume --output-dir "$OUT"
done
