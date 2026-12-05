#!/bin/bash
# Evaluate RL checkpoints as they appear: hardlink-copy models/it{k} (the loop deletes old merged
# models) and run the first-128 x 4 evaluation on GPUs 0-1, one checkpoint at a time.
cd /work5/qixint/negotiation_final
M=/work5/qixint/models/bpg_rl_policy
PY=/work5/qixint/miniconda3/envs/research/bin/python
WAIT_PID=${WAIT_PID:-}
for k in 2 4 6 8; do
  until [ -f $M/it$k/merge_info.json ]; do
    [ -d $M/it$k ] || true
    sleep 60
  done
  [ -d $M/eval_new_it$k ] || cp -al $M/it$k $M/eval_new_it$k
  echo "$(date) snapshot it$k"
done &
SNAP=$!
if [ -n "$WAIT_PID" ]; then while kill -0 $WAIT_PID 2>/dev/null; do sleep 30; done; fi
for k in 2 4 6 8; do
  until [ -f $M/eval_new_it$k/merge_info.json ]; do sleep 60; done
  echo "$(date) evaluating it$k"
  $PY tools/bpg_rl_eval.py --policy $M/eval_new_it$k --out runs/bpg/rl/eval_first128x4_new_it$k
done
wait $SNAP
