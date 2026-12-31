#!/usr/bin/env bash
# M3 post-hoc error analysis (docs/M3_ERROR_ANALYSIS_PLAN.md), simulated Franka Panda (MuJoCo):
# stage A (per-frame predictions, frozen settings, one model at a time), stage B (pixel classes),
# stage C (analyses and report). Resumable: finished splits are skipped.
#   nohup bash scripts/run_posthoc.sh > results/posthoc/posthoc_run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=osmesa
PY=.venv/bin/python
echo "start $(date '+%F %T'), commit $(git rev-parse HEAD)"
for m in P0 P1 P1_jitter P3; do $PY scripts/posthoc_dump_predictions.py --model $m; done
$PY scripts/posthoc_scene_labels.py
$PY scripts/posthoc_analysis.py
echo "done $(date '+%F %T')"
