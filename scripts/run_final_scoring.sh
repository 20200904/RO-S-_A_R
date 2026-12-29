#!/usr/bin/env bash
# Final, once-only scoring of the human-detection models (simulated Franka Panda, MuJoCo) on all
# test splits, one model at a time, then the tables. Safe to run again after a crash: splits
# already written are skipped, never re-scored.
#   nohup scripts/run_final_scoring.sh > results/final_scoring.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=osmesa
PY=.venv/bin/python
echo "start $(date '+%F %T'), commit $(git rev-parse HEAD)"
$PY scripts/eval_p0.py --final
$PY scripts/eval_learned.py --model P1 --ckpt runs/perception/P1/best.pt --final
$PY scripts/eval_learned.py --model P1 --ckpt runs/perception/P1_jitter/best.pt --tag _jitter --final
$PY scripts/eval_learned.py --model P3 --final
$PY scripts/make_perception_tables.py > /dev/null
echo "done $(date '+%F %T')"
