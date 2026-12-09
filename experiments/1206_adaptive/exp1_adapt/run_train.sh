#!/bin/bash
# 새 SAC 9개 (hist / probe / full x 시드 0~2). 메모리(학습 1개 ~2.3GB) 때문에 동시에 PAR(기본 5)개씩. 끝난 모델은 건너뜀.
cd "$(dirname "$0")/.."; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs
for s in 0 1 2; do for v in probe hist full; do echo "$v $s"; done; done | \
  xargs -P ${PAR:-5} -L 1 bash -c 'python exp1_adapt/train.py $0 $1 > logs/train_$0_s$1.log 2>&1; echo "$(date +%H:%M) done $0 $1"'
echo "train done $(date +%H:%M)"
