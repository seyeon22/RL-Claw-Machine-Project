#!/bin/bash
# 4순위: 집게 힘(1~10N) + 속도 공동 제어. Full 관측 / Phase 관측, 학습 시드 3개씩
cd "$(dirname "$0")/../.."
E=experiments/exp4_force_speed_joint_1126
for s in 0 1 2; do
  python experiments/common/train.py --out $E/models --name joint --obs-mode full --variable-force --seed $s > $E/logs/train_joint_s${s}.log 2>&1 &
  python experiments/common/train.py --out $E/models --name jointphase --obs-mode phase --variable-force --seed $s > $E/logs/train_jointphase_s${s}.log 2>&1 &
done
wait
