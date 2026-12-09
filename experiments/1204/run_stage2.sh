#!/bin/bash
# 2단계: 데이터 수집 -> 운반 SAC -> 온라인 RL 전부 -> 오프라인 -> 미세조정·DR -> 평가.  끝난 것은 건너뛴다 (다시 실행 가능)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs models
q() { xargs -P ${PAR:-18} -L 1 bash -c 'nice -n 5 python train_one.py $0 $1 > logs/$0_s$1.log 2>&1 || echo "FAIL $0 $1"'; }
step() { echo "== $(date +%H:%M) $*"; }
step rule;    [ -f best_rule.json ] || python choose.py rule
step data;    python exp5_offline/collect.py
step low_sac; for s in 0 1 2; do python exp3_ablation/train_low_sac.py $s > logs/low_sac_s$s.log 2>&1 & done; wait
              [ -f exp3_ablation/chosen_low.json ] || python choose.py low
step online;  for s in 0 1 2 3 4; do for n in ddqn ppo a2c_n5 dqn a2c_n1; do echo "$n $s"; done; done | q
              [ -f best_rl.json ] || python choose.py rl
step horizon; B=$(python -c "import json;print(json.load(open('best_rl.json'))['name'])")
              for s in 0 1 2 3 4; do for n in ddqn_g0 ddqn_g90 a2c_n3 ppo_l0 ppo_l100 ppo_g0 ${B}_sac ${B}_dr; do echo "$n $s"; done; done | q
step offline; python exp5_offline/select_hp.py > exp5_offline/tune.log 2>&1
              for s in 0 1 2 3 4; do for d in expert noisy mixed random; do for a in bc dqn cql iql; do echo "$d $a $s"; done; done; done \
                | xargs -P 18 -L 1 python exp5_offline/train.py
              python choose.py offline
              for s in 0 1 2; do python exp5_offline/dagger.py $s; done
step finetune; for s in 0 1 2 3 4; do for n in ft_cql ft_bc; do echo "$n $s"; done; done | q
for e in exp2 exp4 exp3 exp5 exp6; do step eval $e; python evaluate.py $e > logs/eval_$e.log 2>&1 || echo "FAIL eval $e"; done
step exp1;    python exp1_heuristics/evaluate.py > logs/eval_exp1.log 2>&1 || echo "FAIL exp1"
step ALL DONE
