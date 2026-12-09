#!/bin/bash
# 1207_cuboid 전체 실행 (끝난 학습·평가는 건너뜀, 다시 실행 가능).  세션과 무관하게:  setsid nohup ./run_all.sh > logs/run_all.out 2>&1 &
# 20코어 기준: 학습 1개 = 병렬 환경 4개 + 본 프로세스 -> 동시에 4개.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs results models
step() { echo "== $(date +%m-%d\ %H:%M) $*"; }
export LOW_STEPS=${LOW_STEPS:-500000} HL_ATTEMPTS=${HL_ATTEMPTS:-30000}

[ -f results/pilot_pile.csv ] || { step pilot; python pilot.py > logs/pilot.log 2>&1 || { echo "FAIL pilot"; exit 1; }; }
[ -f results/hl_rules.json ] || { step tune; NPROC=19 python tune_rules.py > logs/tune_rules.log 2>&1 || { echo "FAIL tune"; exit 1; }; }

step "train HL (C, D) x 3"
for s in 0 1 2; do for m in D C; do echo "$m $s"; done; done | \
  HL_ENVS=6 xargs -P 3 -L 1 bash -c 'python hl_rl.py $0 $1 > logs/train_hl_$0_s$1.log 2>&1; echo "$(date +%H:%M) done hl $0 $1"'
step "exp1 val -> hl_choice"; NPROC=19 python evaluate.py exp1_val > logs/exp1_val.log 2>&1 || { echo "FAIL exp1_val"; exit 1; }

step "train low: PPO/SAC R3 (3개씩 동시) + RPPO (1개씩)"
( for s in 0 1 2; do echo "rppo R3 $s"; done | xargs -P 1 -L 1 bash -c \
  'python train_low.py $0 $1 $2 > logs/train_low_$0_$1_s$2.log 2>&1; echo "$(date +%H:%M) done low $0 $1 $2"' ) &
RPPO=$!
for s in 0 1 2; do for a in sac ppo; do echo "$a R3 $s"; done; done | xargs -P 3 -L 1 bash -c \
  'python train_low.py $0 $1 $2 > logs/train_low_$0_$1_s$2.log 2>&1; echo "$(date +%H:%M) done low $0 $1 $2"'
step "exp2 val -> low_choice"; NPROC=4 python evaluate.py exp2_val > logs/exp2_val.log 2>&1 || { echo "FAIL exp2_val"; exit 1; }
ALGO=$(python -c "import json; print(json.load(open('results/low_choice.json'))['algo'])")

step "train exp3 ($ALGO R1 R2 R4) + eval exp1"
( NPROC=3 python evaluate.py exp1 > logs/eval_exp1.log 2>&1 ) &
for s in 0 1 2; do for r in R1 R2 R4; do echo "$ALGO $r $s"; done; done | xargs -P 3 -L 1 bash -c \
  'python train_low.py $0 $1 $2 > logs/train_low_$0_$1_s$2.log 2>&1; echo "$(date +%H:%M) done low $0 $1 $2"'
wait $RPPO
wait
step "eval exp2, exp3, exp4"
NPROC=19 python evaluate.py exp2 > logs/eval_exp2.log 2>&1 || echo "FAIL exp2"
NPROC=19 python evaluate.py exp3 > logs/eval_exp3.log 2>&1 || echo "FAIL exp3"
NPROC=19 python evaluate.py exp4 > logs/eval_exp4.log 2>&1 || echo "FAIL exp4"
NPROC=19 python evaluate.py exp1 > logs/eval_exp1.log 2>&1
step figures; python make_figures.py > logs/figures.log 2>&1 || echo "FAIL figures"
step ALL DONE
