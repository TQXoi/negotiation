#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=/work5/qixint/negotiation_final
RUNTIME_DIR=/work5/qixint/venvs/negotiation-qwen35-cu128
export TMPDIR="$PROJECT_ROOT/runs/model_setup_20261204/install_tmp"
export PIP_NO_CACHE_DIR=1
mkdir -p "$TMPDIR"
if [ ! -x "$RUNTIME_DIR/bin/python" ]; then
  /work5/qixint/miniconda3/envs/research/bin/python -m venv "$RUNTIME_DIR"
fi
"$RUNTIME_DIR/bin/python" -m pip install --disable-pip-version-check 'vllm==0.18.0' 'transformers==4.57.6'
"$RUNTIME_DIR/bin/python" -m pip freeze > "$PROJECT_ROOT/runs/model_setup_20261204/qwen_runtime_freeze.txt"
"$RUNTIME_DIR/bin/python" -c 'import torch; from importlib.metadata import version; print("torch",torch.__version__,"CUDA",torch.version.cuda,"vllm",version("vllm"),"transformers",version("transformers"))'
