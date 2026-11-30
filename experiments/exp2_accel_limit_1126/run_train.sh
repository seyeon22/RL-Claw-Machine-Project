#!/bin/bash
# 2순위: 최대 가속도 12 m/s^2 환경에서 SAC-Full / SAC-Phase 재학습 (시드 3개씩). 끝난 학습은 건너뜀
cd "$(dirname "$0")/../.."
E=experiments/exp2_accel_limit_1126
A=$(python -c "import json;print(json.load(open('$E/chosen_accel.json'))['max_accel'])")
for s in 0 1 2; do
  for m in full phase; do
    python experiments/common/train.py --out $E/models --name ${m}_acc --obs-mode $m --max-accel $A --seed $s > $E/logs/train_${m}_acc_s${s}.log 2>&1 &
  done
done
wait
