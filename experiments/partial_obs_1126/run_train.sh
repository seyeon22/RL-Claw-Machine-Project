#!/bin/bash
# 불완전 관측 실험 학습 큐 (7개 모델 x 시드 3개 = 21개, 동시 4개, 끝난 학습은 건너뜀)
#   full    : SAC-Full (Oracle, 정확한 전체 상태)        a=[F,v]
#   partial : SAC-Partial (오차 포함 현재 관측 1개)       a=[F,v]
#   history : SAC-History (오차 포함 최근 관측 4개)       a=[F,v]
#   hist_v  : SAC-History 속도만 (F = chosen_rule.json 의 규칙 최적 힘 고정, 힘 페널티 동일)  a=[v]
#   grasp   : SAC-History + 집는 위치 보정 (3순위)       a=[F,v,dx,dy]
#   partial_clean / history_clean : 잡음 0, 지연 0 (Oracle 과의 차이 분해용)
cd "$(dirname "$0")"
echo 1000 > /proc/self/oom_score_adj 2>/dev/null
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
F=$(python -c "import json;print(json.load(open('chosen_rule.json'))['F'])")
{
  for s in 0 1 2; do
    echo "full $s --obs-mode full"
    echo "partial $s --obs-mode partial --history 1"
    echo "history $s --obs-mode partial --history 4"
    echo "hist_v $s --obs-mode partial --history 4 --fixed-force $F"
    echo "grasp $s --obs-mode partial --history 4 --grasp-control"
  done
  for s in 0 1 2; do     # 추가 분해: 잡음·지연 없는 정확한 위치 (공 속도·접촉력은 여전히 없음)
    echo "partial_clean $s --obs-mode partial --history 1 --obs-noise 0 --obs-delay 0"
    echo "history_clean $s --obs-mode partial --history 4 --obs-noise 0 --obs-delay 0"
  done
} | xargs -P ${PAR:-4} -L 1 bash -c 'n=$0; s=$1; shift 1; nice -n 10 python train_po.py --name $n --seed $s "$@" > logs/train_${n}_s${s}.log 2>&1; echo "train done $n s$s $(date +%H:%M) $(tail -1 logs/train_${n}_s${s}.log)"'
echo "TRAIN ALL DONE $(date)"
