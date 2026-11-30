"""
2순위 실험: 집게 최대 가속도 제한 (모든 정책에 동일 적용되는 환경 물리)
==========================================================================
- 환경: 속도 명령은 그대로 a_t = [v_t] 이지만, 집게 명령점 속도 벡터는 최대 가속도 a_max 로만 바뀐다.
        waypoint 에 다가가면 a_max 로 감속해 멈춘다 (사다리꼴 속도). 관측에 현재 실제 명령 속도 1차원 추가.
- a_max 는 calibrate_accel.py 결과로 선택 (chosen_accel.json)
- 이 환경에서 SAC-Full / SAC-Phase 를 처음부터 다시 학습 (1순위와 같은 커리큘럼)
- 규칙도 이 환경에서 다시 튜닝 (튜닝 시드 200~229)
- 참고: 가속도 제한 없이 학습한 1순위 SAC-Full 을 그대로 넣어 본 결과 (zero-shot)
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from common.runner import (BASE_TASK, EVAL_EPISODES, EVAL_SEED, TUNE_SEED, evaluate, model_env_kwargs,  # noqa: E402
                           paired_diff, summarize)
from common.policies import SCHEDULE_TUNED  # noqa: E402

NPROC = int(os.environ.get("NPROC", 4))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
EXP1 = os.path.join(os.path.dirname(HERE), "exp1_state_ablation_1126")
A_MAX = json.load(open(os.path.join(HERE, "chosen_accel.json")))["max_accel"]
TASK = dict(BASE_TASK, max_accel=A_MAX)


def sched(lv0, lv1, vt):
    return {"kind": "schedule", "params": dict(lift_v0=lv0, lift_v1=lv1, lift_ramp=0.4, trans_v0=vt, v_transport=vt)}


def main():
    tune = range(TUNE_SEED, TUNE_SEED + 30)
    evals = range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)

    gpath = os.path.join(OUT, "rule_grid_tune.csv")
    if not os.path.exists(gpath):
        jobs = [("schedule (no-accel tuned)", SCHEDULE_TUNED, TASK, tune)]
        for lv0, lv1, vt in itertools.product((0.25, 0.5), (0.5, 0.8), (0.6, 0.8, 1.0)):
            jobs.append((f"schedule lift {lv0}>{lv1}, transport {vt}", sched(lv0, lv1, vt), TASK, tune))
        for v in (0.4, 0.6, 0.8, 1.0):
            jobs.append((f"fixed v={v}", {"kind": "fixed", "v": v}, TASK, tune))
        for vc in (0.4, 0.6, 0.8):
            jobs.append((f"empty 1.0 / carry {vc}", {"kind": "phase_rule", "v_empty": 1.0, "v_carry": vc}, TASK, tune))
        df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_grid"))
        summarize(df).to_csv(gpath)
    grid = pd.read_csv(gpath, index_col=0)
    print(grid[["return", "success", "drops", "time"]].round(2).to_string())
    best_sched = grid[grid.index.str.startswith("schedule lift")]["return"].idxmax()
    best_fixed = grid[grid.index.str.startswith("fixed")]["return"].idxmax()
    best_phase = grid[grid.index.str.startswith("empty")]["return"].idxmax()

    def spec_of(lab):
        if lab.startswith("schedule lift"):
            a, b = lab.split("lift ")[1].split(", transport ")
            lv0, lv1 = map(float, a.split(">"))
            return sched(lv0, lv1, float(b))
        if lab.startswith("fixed"):
            return {"kind": "fixed", "v": float(lab.split("=")[1])}
        return {"kind": "phase_rule", "v_empty": 1.0, "v_carry": float(lab.split("carry ")[1])}

    epath = os.path.join(OUT, "eval_episodes.csv")
    if not os.path.exists(epath):
        jobs = []
        for kind, grp in (("full_acc", "SAC-Full"), ("phase_acc", "SAC-Phase")):
            for p in sorted(glob.glob(os.path.join(HERE, "models", f"{kind}_s?.zip"))):
                s = os.path.basename(p)[len(kind) + 2:-4]
                jobs.append((f"{grp} (accel) s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        for s in (0, 1, 2):
            p = os.path.join(EXP1, "models", f"full_s{s}.zip")
            if os.path.exists(p):
                jobs.append((f"(zero-shot) SAC-Full no-accel s{s}", {"kind": "sac", "path": p, "obs_dim": 37},
                             dict(model_env_kwargs(p), max_accel=A_MAX), evals))
        jobs += [(f"Rule: {best_sched} (tuned)", spec_of(best_sched), TASK, evals),
                 ("Rule: schedule (no-accel tuned)", SCHEDULE_TUNED, TASK, evals),
                 (f"Rule: {best_phase} (tuned)", spec_of(best_phase), TASK, evals),
                 (f"Rule: {best_fixed} (tuned)", spec_of(best_fixed), TASK, evals)]
        df, traj = evaluate(jobs, NPROC, record=True, cache=os.path.join(OUT, "cache_eval"))
        df.to_csv(epath, index=False)
        traj.to_csv(os.path.join(OUT, "eval_traj.csv.gz"), index=False)
    df = pd.read_csv(epath)
    s = summarize(df)
    s.to_csv(os.path.join(OUT, "eval_summary.csv"))
    print(s[["return", "return_se", "success", "drops", "time", "pushes", "carries"]].round(2).to_string())

    rows = []
    labels = set(df.label)
    rule = f"Rule: {best_sched} (tuned)"
    for s_ in (0, 1, 2):
        for a, b in ((f"SAC-Full (accel) s{s_}", f"SAC-Phase (accel) s{s_}"), (f"SAC-Full (accel) s{s_}", rule),
                     (f"SAC-Phase (accel) s{s_}", rule)):
            if a in labels and b in labels:
                m, lo, hi, n = paired_diff(df, a, b)
                rows.append(dict(a=a, b=b, diff=m, ci_lo=lo, ci_hi=hi, n=n))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(os.path.join(OUT, "paired_diffs.csv"), index=False)
    print("\n[paired differences, 95% CI]\n" + pdf.round(2).to_string())

    traj = pd.read_csv(os.path.join(OUT, "eval_traj.csv.gz"))
    t = traj[traj.phase.isin(["DESCEND", "CLOSE", "LIFT", "TRANSPORT", "LOWER"])]
    prof = t.groupby(["label", "phase"])[["speed", "hand_speed"]].mean().unstack()
    prof.to_csv(os.path.join(OUT, "speed_profile_by_phase.csv"))
    print("\n[commanded speed / actual hand speed by phase]\n" + prof.round(2).to_string())


if __name__ == "__main__":
    main()
