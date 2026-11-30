#!/bin/bash
# 1순위: SAC-Full (기존 37차원 관측) vs SAC-Phase (단계+진행률 13차원), 학습 시드 3개씩, 원본과 같은 커리큘럼
cd "$(dirname "$0")/../.."
E=experiments/exp1_state_ablation_1126
for s in 0 1 2; do
  for m in full phase; do
    python experiments/common/train.py --out $E/models --name $m --obs-mode $m --seed $s > $E/logs/train_${m}_s${s}.log 2>&1 &
  done
done
wait
