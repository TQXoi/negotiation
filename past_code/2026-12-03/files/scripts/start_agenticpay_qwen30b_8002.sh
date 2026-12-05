#!/usr/bin/env bash
set -euo pipefail

# Keep the historical acting/seller backbone available in a server-side tmux
# session while the long AgenticPay matrix runs. Override GPU pair only when
# the host's resource allocation changes.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT_DIR/runs/agenticpay/formal_20260915/server"
mkdir -p "$LOG_DIR"
export CUDA_VISIBLE_DEVICES="${NEGOTIATION_SERVER_GPUS:-4,5}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
exec /work5/qixint/venvs/vllm-cu124/bin/vllm serve \
  /work5/qixint/models/Qwen3-30B-A3B-Instruct-2507 \
  --served-model-name Qwen3-30B-A3B-Instruct-2507-base \
  --host 127.0.0.1 --port 8002 --tensor-parallel-size 2 \
  --max-model-len 12288 --gpu-memory-utilization 0.80 --max-num-seqs 4
