#!/bin/bash
# 관측 지연 실험 학습 큐 (9개 모델 x 시드 3개 = 27개, 동시 4개, 끝난 학습은 건너뜀). 시드 0 을 먼저 모두 돌린다.
#   rd_easy / rd_med / rd_hard : History(4프레임) + 지연 U(0,50) / U(0,100) / U(0,200)ms, 에피소드마다
#   rd_hard_p1                 : 1프레임 + 지연 U(0,200)ms
#   da_hard / da_hard_p1       : 위 두 개 + 지연값을 관측에 추가 (DelayAware)
#   jit_hard                   : History + 지연 U(0,200)ms 를 관측마다 새로 뽑음 (jitter)
#   pred_cv / pred_hand        : 1프레임 + 지연 U(0,200)ms, 현재 위치 예측값 제공 (등속도 / 집게 움직임 보정)
cd "$(dirname "$0")"
echo 1000 > /proc/self/oom_score_adj 2>/dev/null
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
{
  for s in 0 1 2; do
    echo "rd_hard $s --history 4 --delay 0 0.2"
    echo "da_hard $s --history 4 --delay 0 0.2 --delay-aware"
    echo "pred_hand $s --history 1 --delay 0 0.2 --predict hand"
    echo "rd_hard_p1 $s --history 1 --delay 0 0.2"
    echo "da_hard_p1 $s --history 1 --delay 0 0.2 --delay-aware"
    echo "pred_cv $s --history 1 --delay 0 0.2 --predict cv"
    echo "jit_hard $s --history 4 --delay 0 0.2 --delay-mode frame"
    echo "rd_med $s --history 4 --delay 0 0.1"
    echo "rd_easy $s --history 4 --delay 0 0.05"
  done
} | xargs -P ${PAR:-4} -L 1 bash -c 'n=$0; s=$1; shift 1; nice -n 10 python train_lat.py --name $n --seed $s --obs-mode partial "$@" > logs/train_${n}_s${s}.log 2>&1; echo "train done $n s$s $(date +%H:%M) $(tail -1 logs/train_${n}_s${s}.log)"'
echo "TRAIN ALL DONE $(date)"
