"""
1순위 실험 보조 분석 (evaluate.py 다음에 실행)
 A) 개입 실험: 학습된 SAC-Full 에 집은 뒤(CLOSE~LOWER) 물체 상태 입력을 '단계별 평균값' 으로 고정해서 넣으면
    성능이 얼마나 떨어지나?  (떨어지지 않으면 학습된 정책이 그 입력을 거의 쓰지 않는다는 뜻)
    그룹: all (물체 속도/상대위치/접촉/벌림/미끄러짐 전부), velocity (물체 속도만), position+slip (상대위치+미끄러짐)
 B) 행동 설명력: 운반 중 SAC 의 속도 명령을 (단계, 경과 시간) 만으로 얼마나 설명하나 vs 물체 상태를 더하면?
    HistGradientBoosting, 평가 시드 단위 GroupKFold 교차검증 R^2
 C) 행동의 부드러움: 운반 중 제어 스텝당 속도 명령 변화량 |Δv|
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from common.runner import EVAL_EPISODES, EVAL_SEED, evaluate, model_env_kwargs, paired_diff, summarize  # noqa: E402

NPROC = int(os.environ.get("NPROC", 4))
OUT = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
SEEDS = (0, 1, 2)
MASK_PHASES = ("CLOSE", "LIFT", "TRANSPORT", "LOWER")


def masked_eval():
    path = os.path.join(OUT, "masked_episodes.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    tr = pd.read_csv(os.path.join(OUT, "tune_traj_full.csv.gz"))
    ocols = [f"o{i}" for i in range(37)]
    evals = range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)
    jobs = []
    for s in SEEDS:
        p = os.path.join(MODELS, f"full_s{s}.zip")
        g = tr[tr.label == f"full_s{s}"]
        means, offs = {}, {}
        for ph in MASK_PHASES:
            x = g[g.phase == ph][ocols].to_numpy()
            means[ph] = x.mean(0).tolist()
            offs[ph] = (x[:, 6:9] - x[:, 0:3]).mean(0).tolist()
        for grp in ("all", "velocity", "position+slip"):
            spec = {"kind": "sac_masked", "path": p, "means": means, "pos_offset": offs, "group": grp}
            jobs.append((f"SAC-Full s{s} | frozen {grp}", spec, model_env_kwargs(p), evals))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_masked"))
    df.to_csv(path, index=False)
    return df


def r2_analysis(traj: pd.DataFrame) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, cross_val_score
    rows = []
    feat_sets = {
        "phase+time": ["ph", "phase_t", "carry_t"],
        "+object state (observable)": ["ph", "phase_t", "carry_t", "rel_xy", "rel_z", "relvel", "slip", "f_meas"],
        "+hidden mass/friction": ["ph", "phase_t", "carry_t", "rel_xy", "rel_z", "relvel", "slip", "f_meas",
                                  "mass", "friction"],
    }
    car = traj[traj.phase.isin(["LIFT", "TRANSPORT", "LOWER"])].copy()
    car["ph"] = car.phase.map({"LIFT": 0, "TRANSPORT": 1, "LOWER": 2})
    car["slip"] = car["slip"].fillna(0.0)
    for lab, g in car.groupby("label"):
        if not (lab.startswith("SAC") or lab.startswith("(ref)")):
            continue
        r = dict(label=lab, n=len(g), speed_std=g.speed.std())
        for name, cols in feat_sets.items():
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0)
            sc = cross_val_score(m, g[cols].to_numpy(), g.speed.to_numpy(), groups=g.seed.to_numpy(),
                                 cv=GroupKFold(5), scoring="r2")
            r[name] = sc.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def smoothness(traj: pd.DataFrame) -> pd.DataFrame:
    t = traj.sort_values(["label", "seed", "step"]).copy()
    t["dv"] = t.groupby(["label", "seed"])["speed"].diff().abs()
    car = t[t.phase.isin(["LIFT", "TRANSPORT", "LOWER"])]
    out = car.groupby("label").agg(mean_abs_dv=("dv", "mean"), p95_abs_dv=("dv", lambda x: x.quantile(0.95)),
                                   carry_speed=("speed", "mean"))
    ph = car.groupby(["label", "phase"])["speed"].mean().unstack()
    return out.join(ph)


def main():
    ev = pd.read_csv(os.path.join(OUT, "eval_episodes.csv"))
    mk = masked_eval()
    both = pd.concat([ev, mk])
    s = summarize(both)
    keep = [l for l in s.index if l.startswith("SAC-Full")]
    s.loc[keep].to_csv(os.path.join(OUT, "masked_summary.csv"))
    print(s.loc[keep][["return", "return_se", "success", "drops", "time"]].round(2).to_string())
    rows = []
    for sd in SEEDS:
        for grp in ("all", "velocity", "position+slip"):
            m, lo, hi, n = paired_diff(both, f"SAC-Full s{sd} | frozen {grp}", f"SAC-Full s{sd}")
            rows.append(dict(seed=sd, group=grp, diff=m, ci_lo=lo, ci_hi=hi))
    md = pd.DataFrame(rows)
    md.to_csv(os.path.join(OUT, "masked_paired.csv"), index=False)
    print("\n[frozen - original, paired]\n" + md.round(2).to_string())
    print("\n[mean over seeds]\n" + md.groupby("group")["diff"].agg(["mean", "std"]).round(2).to_string())

    traj = pd.read_csv(os.path.join(OUT, "eval_traj.csv.gz"))
    r2 = r2_analysis(traj)
    r2.to_csv(os.path.join(OUT, "action_r2.csv"), index=False)
    print("\n[R^2 of carry-phase speed command]\n" + r2.round(3).to_string())
    sm = smoothness(traj)
    sm.to_csv(os.path.join(OUT, "action_smoothness.csv"))
    print("\n[carry-phase speed & smoothness]\n" + sm.round(3).to_string())


if __name__ == "__main__":
    main()
