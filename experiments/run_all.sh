#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/data/workspace/venv/bin/python3}"
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="/data/workspace/huggingface_cache"
mkdir -p /data/workspace/graphragent-wm/{corpus,results,logs}

$PYTHON step1_build_states.py | tee /data/workspace/graphragent-wm/logs/step1.log
$PYTHON step2_train_wm.py     | tee /data/workspace/graphragent-wm/logs/step2.log
$PYTHON step3_wm_vs_graphrag.py | tee /data/workspace/graphragent-wm/logs/step3.log
echo "Done. Results: /data/workspace/graphragent-wm/results/wm_experiment_results.json"