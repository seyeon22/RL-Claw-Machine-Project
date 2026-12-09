#!/bin/bash
# 1206_adaptive 전체 실행 (끝난 학습·평가는 건너뜀, 다시 실행 가능).  세션과 무관하게:  setsid nohup ./run_all.sh > logs/run_all.out 2>&1 &
# 메모리: 학습 1개 ~2.3GB -> 동시에 PAR(기본 5)개. 32GB 기계 기준.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs
step() { echo "== $(date +%m-%d\ %H:%M) $*"; }
step check;    python check_same.py > logs/check_same.log 2>&1
step pilot;    python pilot/pilot_probe.py > logs/pilot.log 2>&1 || { echo "FAIL pilot"; exit 1; }
step "train + tune rules"
./exp1_adapt/run_train.sh > logs/run_train.out 2>&1 &
NPROC=4 python exp1_adapt/tune_rules.py > logs/tune_rules.log 2>&1 || echo "FAIL tune"
wait
step extract;  python exp2_verify/extract.py > logs/exp2_extract.log 2>&1 || echo "FAIL extract"
step exp1 eval; python exp1_adapt/evaluate.py > logs/exp1_eval.log 2>&1 || echo "FAIL exp1 eval"
step exp2 eval; python exp2_verify/evaluate.py > logs/exp2_eval.log 2>&1 || echo "FAIL exp2 eval"
step behavior; python exp2_verify/behavior.py > logs/exp2_behavior.log 2>&1 || echo "FAIL behavior"
step figures;  python make_figures.py > logs/figures.log 2>&1
step ALL DONE
