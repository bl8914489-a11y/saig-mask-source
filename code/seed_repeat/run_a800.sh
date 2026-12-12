#!/bin/bash
# Batch runner for the seed-repeat / bear-rerun round (single worker; existing outputs are skipped, safe to restart)
# Usage: nohup bash run_a800.sh > /dev/null 2>&1 &
V=python
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_ENDPOINT=https://huggingface.co
echo "[$(date '+%F %T')] RUN_A800 start" >> <HOME>/r2.log
rm -f <OUT>/output_r2/.locks/*.lock
$V <REPO>/code/seed_repeat/r2_sched.py 1 >> <HOME>/r2.log 2>&1
echo "[$(date '+%F %T')] ALL_JOBS_FINISHED; metrics" >> <HOME>/r2.log
bash <REPO>/code/seed_repeat/env_a800.sh
$V <REPO>/code/seed_repeat/metrics_r2.py >> <OUT>/logs_r2/metrics_r2.log 2>&1
echo "[$(date '+%F %T')] METRICS rc=$? -> <OUT>/results_r2/r2_metrics.csv" >> <HOME>/r2.log
