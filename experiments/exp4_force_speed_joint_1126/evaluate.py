"""
4순위 실험: 집게 힘 + 속도 공동 제어 (프로젝트 확장)
====================================================
과제: 현재 과제(공, 충격+위치 오차, 배출구 16cm) 그대로, 단 집게 힘도 RL 이 결정 (1~10N, 힘 페널티 λ1=0.5).
  a_t = [F_t, v_t].  보상 = 원본 식 그대로 (힘 페널티 포함).
비교
- SAC-Joint (Full 관측) : 이 과제로 학습 (시드 여러 개)
- SAC-Full (속도만, 4N 고정) : 1순위 모델. 힘 고정 과제에서 평가 (task_score 로만 비교)
- 규칙: 단계별 속도 규칙 x 고정 힘 격자 (튜닝 시드에서 선택), oracle 힘+속도 규칙 (질량/마찰을 직접 봄)
지표: return (힘 페널티 포함), task_score (힘 페널티 제외 = 20성공+2들기-10낙하-시간), 평균 힘
"""

from __future__ import annotations

import glob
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
JOINT_TASK = dict(BASE_TASK, grip_force=None)      # 힘 가변 (1~10N)

SPEEDS = {"base(0.25>0.5, 0.5>0.6)": dict(lift_v0=0.25, lift_v1=0.5, lift_ramp=0.4, trans_v0=0.5, v_transport=0.6),
          "fast(0.3>0.7, 0.6>0.8)": dict(lift_v0=0.3, lift_v1=0.7, lift_ramp=0.4, trans_v0=0.6, v_transport=0.8),
          "faster(0.4>0.9, 0.8>1.0)": dict(lift_v0=0.4, lift_v1=0.9, lift_ramp=0.4, trans_v0=0.8, v_transport=1.0)}
FORCES = (4.0, 5.0, 6.0, 8.0, 10.0)


def main():
    tune = range(TUNE_SEED, TUNE_SEED + 30)
    evals = range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)

    # ---------------- 규칙 튜닝: 고정 힘 x 단계별 속도 ----------------
    gpath = os.path.join(OUT, "rule_grid_tune.csv")
    if not os.path.exists(gpath):
        jobs = []
        for sn, sp in SPEEDS.items():
            for F in FORCES:
                jobs.append((f"F={F}|{sn}", {"kind": "force", "F": F, "base": {"kind": "schedule", "params": sp}},
                             JOINT_TASK, tune))
        df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_grid"))
        summarize(df).to_csv(gpath)
    grid = pd.read_csv(gpath, index_col=0)
    print(grid[["return", "task_score", "success", "drops", "time"]].round(2).to_string())
    best_lab = grid["return"].idxmax()
    F_best, sn_best = best_lab.split("|")
    F_best = float(F_best.split("=")[1])
    print("best rule on tuning seeds:", best_lab)

    # ---------------- 최종 평가 ----------------
    epath = os.path.join(OUT, "eval_episodes.csv")
    if not os.path.exists(epath):
        jobs = []
        for p in sorted(glob.glob(os.path.join(HERE, "models", "joint_s?.zip"))):
            s = os.path.basename(p)[len("joint_s"):-4]
            jobs.append((f"SAC-Joint s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        for p in sorted(glob.glob(os.path.join(HERE, "models", "jointphase_s?.zip"))):
            s = os.path.basename(p)[len("jointphase_s"):-4]
            jobs.append((f"SAC-Joint-Phase s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        for s in (0, 1, 2):
            p = os.path.join(EXP1, "models", f"full_s{s}.zip")
            if os.path.exists(p):
                jobs.append((f"(4N fixed task) SAC-Full s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        jobs.append(("(4N fixed task) Schedule rule (tuned)", SCHEDULE_TUNED, BASE_TASK, evals))
        jobs.append((f"Rule: F={F_best:g} + {sn_best} (tuned)",
                     {"kind": "force", "F": F_best, "base": {"kind": "schedule", "params": SPEEDS[sn_best]}},
                     JOINT_TASK, evals))
        for F in (4.0, 10.0):
            jobs.append((f"Rule: F={F:g} + base speeds",
                         {"kind": "force", "F": F, "base": {"kind": "schedule", "params": SPEEDS["base(0.25>0.5, 0.5>0.6)"]}},
                         JOINT_TASK, evals))
        jobs.append(("Oracle force+speed rule *", {"kind": "oracle"}, JOINT_TASK, evals))
        df, traj = evaluate(jobs, NPROC, record=True, cache=os.path.join(OUT, "cache_eval"))
        df.to_csv(epath, index=False)
        traj.to_csv(os.path.join(OUT, "eval_traj.csv.gz"), index=False)
    df = pd.read_csv(epath)
    s = summarize(df)
    s.to_csv(os.path.join(OUT, "eval_summary.csv"))
    print(s[["return", "return_se", "task_score", "success", "drops", "time", "grip_force"]].round(2).to_string())

    # SAC-Joint 의 힘/속도 전략: 단계별 평균, 숨겨진 질량/마찰에 따른 힘
    traj = pd.read_csv(os.path.join(OUT, "eval_traj.csv.gz"))
    sac = traj[traj.label.str.startswith("SAC-Joint")]
    if len(sac):
        ph = sac[sac.phase.isin(["CLOSE", "LIFT", "TRANSPORT", "LOWER"])]
        t1 = ph.groupby(["label", "phase"])[["force", "speed"]].mean().unstack()
        t1.to_csv(os.path.join(OUT, "joint_strategy_by_phase.csv"))
        print("\n[SAC-Joint mean force/speed by phase]\n" + t1.round(2).to_string())
        car = ph[ph.phase.isin(["LIFT", "TRANSPORT"])].copy()
        car["m_over_mu"] = car.mass / car.friction
        car["difficulty"] = pd.cut(car.m_over_mu, [0, 0.3, 0.7, 1.2, 3.0])
        t2 = car.groupby(["label", "difficulty"], observed=True)[["force", "speed"]].mean()
        t2.to_csv(os.path.join(OUT, "joint_strategy_by_difficulty.csv"))
        print("\n[SAC-Joint force/speed vs hidden mass/friction (LIFT+TRANSPORT)]\n" + t2.round(2).to_string())
        # 충격 직후 힘 변화
        tr = sac.sort_values(["label", "seed", "step"]).copy()
        tr["new_push"] = tr.groupby(["label", "seed"])["pushed_after"].diff().fillna(0) > 0
        rows = []
        for (lab, sd), g in tr.groupby(["label", "seed"]):
            idx = list(g.index[g.new_push])
            for i in idx:
                pos = g.index.get_loc(i)
                for k in range(0, 6):
                    if pos + k < len(g):
                        r = g.iloc[pos + k]
                        rows.append(dict(label=lab, k=k, force=r.force, speed=r.speed, phase=r.phase))
        if rows:
            t3 = pd.DataFrame(rows)
            t3 = t3[t3.phase.isin(["LIFT", "TRANSPORT"])].groupby(["label", "k"])[["force", "speed"]].mean().unstack(0)
            t3.to_csv(os.path.join(OUT, "joint_after_push.csv"))
            print("\n[force/speed around a shock (k=0: 충격이 일어난 제어 스텝(행동은 충격 전 결정), k>=1: 충격 후 결정)]\n"
                  + t3.round(2).to_string())


if __name__ == "__main__":
    main()
