#!/bin/bash
# 되감기 수정(잠든 물체 깨우기) 뒤 다시 구하는 것: 되감기를 쓰는 Lookahead·첫 선택 분석·DAgger + SAC 운반 지연 실험
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
step() { echo "== $(date +%H:%M) $*"; }
step delay; python evaluate.py delay > logs/eval_delay.log 2>&1 || echo "FAIL delay"
step exp1;  python exp1_heuristics/evaluate.py > logs/eval_exp1.log 2>&1 || echo "FAIL exp1"
step dagger; for s in 0 1 2; do python exp5_offline/dagger.py $s || echo "FAIL dagger $s"; done
for e in exp5 exp6; do step eval $e; python evaluate.py $e > logs/eval_$e.log 2>&1 || echo "FAIL eval $e"; done
step ALL DONE
