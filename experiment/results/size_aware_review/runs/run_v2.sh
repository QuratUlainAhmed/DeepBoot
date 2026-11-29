#!/usr/bin/env bash
# v2 batch (small.csv): baseline, size-aware without restart-count term, R1 DP fix, R1 + size-aware.
set -u
cd "$(dirname "$0")/../../../.."
R=experiment/results/size_aware_review/runs
PY=/home/crazi-grace/miniforge3/envs/pollux/bin/python
BASE="--workload ./experiment/workload/small.csv --AFE 1 --AISS 1 --ARYL 0 --log_file 0 --min-nodes 16 --num-gpus 4 --policy dp"
run(){ name=$1; shift; mkdir -p $R/$name; s=$(date +%s); $PY -u simulator.py $BASE --output $R/$name "$@" > $R/$name.stdout.log 2>&1; echo "$name exit=$? secs=$(( $(date +%s)-s ))" >> $R/batch_status.txt; }
run off &
run on_s0.5_beta0 --size_aware_scheduling 1 --size_aware_beta 0 &
run r1_dp --restart_cost_aware_dp 1 &
run r1_dp_plus_s0.5 --restart_cost_aware_dp 1 --size_aware_scheduling 1 &
wait
echo ALL_DONE >> $R/batch_status.txt
