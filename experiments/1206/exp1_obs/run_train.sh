#!/bin/bash
# 실험 1 학습: clean / geometry / full x 시드 0~4 (끝난 것은 건너뜀)
cd "$(dirname "$0")/.."; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1 2 3 4; do for m in clean geometry full; do echo "$m $s"; done; done \
  | xargs -P ${PAR:-15} -L 1 bash -c 'nice -n 5 python exp1_obs/train.py $0 $1 > logs/exp1_$0_s$1.log 2>&1 || echo "FAIL $0 $1"'
echo "== $(date +%H:%M) exp1 train done"
