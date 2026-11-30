"""
2순위 실험 보정: 최대 가속도 a_max 를 몇으로 둘지 고르기 (튜닝 시드 200~229, 30 에피소드).
규칙 정책들의 점수가 a_max 에 따라 어떻게 변하는지 보고, '영향은 있지만 과제가 망가지지 않는' 값을 고른다.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common.runner import BASE_TASK, TUNE_SEED, evaluate, summarize
from common.policies import SCHEDULE_TUNED

POLS = {"schedule(tuned)": SCHEDULE_TUNED, "fixed 0.2": {"kind": "fixed", "v": 0.2},
        "fixed 0.6": {"kind": "fixed", "v": 0.6}, "fixed 1.0": {"kind": "fixed", "v": 1.0},
        "empty1.0/carry0.2": {"kind": "phase_rule", "v_empty": 1.0, "v_carry": 0.2}}
jobs = []
for acc in (None, 4.0, 2.0, 1.0, 0.5):
    for name, spec in POLS.items():
        jobs.append((f"a={acc} | {name}", spec, dict(BASE_TASK, max_accel=acc), range(TUNE_SEED, TUNE_SEED + 30)))
df, _ = evaluate(jobs, processes=int(os.environ.get("NPROC", 8)))
df.to_csv(os.path.join(HERE, "calibrate_accel_episodes.csv"), index=False)
s = summarize(df).sort_index()
s.to_csv(os.path.join(HERE, "calibrate_accel_summary.csv"))
print(s[["return", "success", "drops", "time", "pushes", "carries"]].round(2).to_string())
