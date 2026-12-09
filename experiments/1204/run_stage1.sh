#!/bin/bash
# 1단계: 운반 규칙·선택 규칙 튜닝 -> 알고리즘 예비 실험
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs pilot models
python calib/tune_low.py > calib/tune_low.log 2>&1
python exp1_heuristics/tune_heuristic.py > exp1_heuristics/results/tune.log 2>&1
for s in 100 101; do for a in dqn a2c ppo; do for c in a b c; do echo "pilot_${a}_$c $s"; done; done; done \
  | xargs -P 18 -L 1 bash -c 'python train_one.py $0 $1 > logs/$0_s$1.log 2>&1'
python select_hp.py > pilot/select.log 2>&1
echo STAGE1 DONE
