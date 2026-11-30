#!/bin/bash
# 남은 실험 전체 실행 (재실행하면 끝난 학습/에피소드는 건너뜀)
#   ./experiments/run_all_1126.sh            바로 시작
#   START_AT=16:30 ./experiments/run_all_1126.sh   지정 시각까지 기다렸다 시작
# 부하 제한: 학습 동시 2개, 평가 프로세스 4개, nice 19, OOM 시 이 작업들이 먼저 종료되도록 oom_score_adj=1000
cd "$(dirname "$0")/.."
X=experiments
echo 1000 > /proc/self/oom_score_adj 2>/dev/null
if [ -n "$START_AT" ]; then
  now=$(date +%s); tgt=$(date -d "$START_AT" +%s)
  [ $tgt -gt $now ] && { echo "waiting until $START_AT"; sleep $((tgt - now)); }
fi
echo "start $(date)"
export NPROC=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# ---- 학습 큐 (동시 2개): 4순위 6개 (1단계는 이미 끝남) -> 2순위 6개
train_queue() {
  A=$(python -c "import json;print(json.load(open('$X/exp2_accel_limit_1126/chosen_accel.json'))['max_accel'])")
  {
    for s in 0 1 2; do
      echo "$X/exp4_force_speed_joint_1126 joint full --variable-force $s"
      echo "$X/exp4_force_speed_joint_1126 jointphase phase --variable-force $s"
    done
    for s in 0 1 2; do
      echo "$X/exp2_accel_limit_1126 full_acc full --max-accel=$A $s"
      echo "$X/exp2_accel_limit_1126 phase_acc phase --max-accel=$A $s"
    done
  } | xargs -P 2 -L 1 bash -c 'nice -n 19 python '$X'/common/train.py --out $0/models --name $1 --obs-mode $2 $3 --seed $4 > $0/logs/train_$1_s$4.log 2>&1; echo "train done $1 s$4 $(date +%H:%M)"'
}
train_queue &
TQ=$!

# ---- 평가 (순서대로, 프로세스 4개)
run() { echo "[$(date +%H:%M)] $1"; nice -n 19 python $X/$1 > $X/$(dirname $1)/logs/$(basename $1 .py).log 2>&1 || echo "FAILED $1"; }
run exp1_state_ablation_1126/evaluate.py
run exp1_state_ablation_1126/analyze.py
run exp3_shock_generalization_1126/evaluate.py
wait $TQ
run exp4_force_speed_joint_1126/evaluate.py
run exp2_accel_limit_1126/evaluate.py
echo "ALL DONE $(date)"
