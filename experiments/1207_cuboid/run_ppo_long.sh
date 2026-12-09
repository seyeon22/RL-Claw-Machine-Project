#!/bin/bash
# 추가 실험: PPO 장기 학습 (200만 스텝, 기존 PPO 와 같은 설정·시드, 처음부터). 50만/100만/150만 스텝 모델도 저장.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
step() { echo "== $(date +%m-%d\ %H:%M) $*"; }
step "train PPO 2M x 3"
for s in 0 1 2; do echo $s; done | xargs -P 3 -I{} bash -c \
  'OUT=$PWD/models/low_ppo2M_R3_s{}.zip MON=$PWD/logs/monitor/ppo2M_R3_s{} CKPT=500000,1000000,1500000 LOW_STEPS=2000000 \
   python train_low.py ppo R3 {} > logs/train_low_ppo2M_R3_s{}.log 2>&1; echo "$(date +%H:%M) done ppo2M {}"'
step "eval"; NPROC=19 python evaluate.py ppo_long > logs/eval_ppo_long.log 2>&1 || echo "FAIL eval"
python analysis.py > logs/analysis.log 2>&1; python make_figures.py > logs/figures.log 2>&1
step ALL DONE
