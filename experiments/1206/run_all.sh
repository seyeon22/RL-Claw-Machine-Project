#!/bin/bash
# 1206 전체 실행 (끝난 학습·평가는 건너뜀, 다시 실행 가능).  세션과 무관하게 돌리려면:  setsid nohup ./run_all.sh > logs/run_all.out 2>&1 &
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs
step() { echo "== $(date +%m-%d\ %H:%M) $*"; }
# A. 실험 1 학습 (가장 오래 걸림): A2C x {clean, geometry, full} x 시드 5
( step exp1 train start; PAR=15 ./exp1_obs/run_train.sh; step exp1 train done ) &
A=$!
# B. 실험 2 -> 실험 1 라벨링
step exp2 dr_sac + tune
for s in 0 1 2; do nice -n 5 python exp2_low/train_dr_sac.py $s > logs/dr_sac_s$s.log 2>&1 & done
NPROC=6 python exp2_low/tune.py > logs/exp2_tune.log 2>&1 || echo "FAIL tune"
wait $(jobs -p | grep -v "^$A$") 2>/dev/null
step exp2 eval;    NPROC=8 python exp2_low/evaluate.py > logs/exp2_eval.log 2>&1 || echo "FAIL exp2 eval"
step exp1 label;   [ -f exp1_obs/data/teacher.npz ] || N_LAB=6000 NPROC=8 python exp1_obs/teacher_bc.py label > logs/exp1_label.log 2>&1 || echo "FAIL label"
step exp1 bc;      python exp1_obs/teacher_bc.py fit > logs/exp1_bc.log 2>&1 || echo "FAIL bc"
wait $A
step exp1 eval;    python exp1_obs/evaluate.py > logs/exp1_eval.log 2>&1 || echo "FAIL exp1 eval"
step figures;      python make_figures.py > logs/figures.log 2>&1
step ALL DONE
