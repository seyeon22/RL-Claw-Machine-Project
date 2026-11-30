#!/bin/bash
# 1차 학습 큐(run_train.sh) 가 끝나면: 추가 학습 (NoDelay 참고 모델 3개 + 실험 3 상위 정책 6개) -> 평가 -> 그림
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until grep -q "TRAIN ALL DONE" logs/run_train.out; do sleep 60; done
echo "[$(date +%H:%M)] stage 2 training"
{
  for s in 0 1 2; do echo "lat noise_only $s --history 1 --obs-delay 0"; done
  for s in 0 1 2; do echo "hl sac_grasp $s"; echo "hl rule_servo $s"; done
} | xargs -P 4 -L 1 bash -c 'if [ "$0" = lat ]; then n=$1; s=$2; shift 2; nice -n 10 python train_lat.py --name $n --seed $s --obs-mode partial "$@" > logs/train_${n}_s${s}.log 2>&1; else (cd select && nice -n 10 python train_hl.py --low $1 --seed $2 --steps ${HL_STEPS:-30000} > ../logs/train_hl_$1_s$2.log 2>&1); fi; echo "done $0 $1 $2 $(date +%H:%M)"'
echo "[$(date +%H:%M)] evaluate_latency"
NPROC=18 nice -n 10 python evaluate_latency.py 2>&1 | grep -v -E "argv\[0\]|pybullet build" > logs/evaluate_latency.log || echo "FAILED evaluate_latency"
echo "[$(date +%H:%M)] probe_delay"
NPROC=12 nice -n 10 python probe_delay.py 2>&1 | grep -v -E "argv\[0\]|pybullet build" > logs/probe_delay.log || echo "FAILED probe_delay"
echo "[$(date +%H:%M)] evaluate_hl"
(cd select && NPROC=16 nice -n 10 python evaluate_hl.py 2>&1 | grep -v -E "argv\[0\]|pybullet build" > ../logs/evaluate_hl.log) || echo "FAILED evaluate_hl"
echo "ALL DONE $(date)"
