#!/bin/bash
# 학습이 끝난 뒤 평가 전체 (끝난 에피소드는 캐시에서 건너뜀) -> 그림
cd "$(dirname "$0")"
set -o pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NPROC=${NPROC:-18}
run() { echo "[$(date +%H:%M)] $1"; nice -n 10 python $1 $2 2>&1 | grep -v -E "argv\[0\]|pybullet build" > logs/$(basename $1 .py)$2.log || echo "FAILED $1"; }
run evaluate_main.py
python probe_diagnose.py > logs/probe_diagnose.log 2>&1 || echo "FAILED probe_diagnose.py"
run evaluate_clean.py
run evaluate_grasp.py
run evaluate_robust.py
python make_figures.py
echo "EVAL ALL DONE $(date)"
