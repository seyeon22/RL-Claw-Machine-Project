"""
Step 1~4: 불완전 관측 + 힘·속도 공동 제어 본 실험 (RQ1~RQ3)
==============================================================
평가 시드 10000~10199 (200판, 튜닝/학습에 쓰지 않은 시드). 모든 비교는 같은 시드끼리 짝지어 계산.

정책
- SAC-Full (Oracle)       : 정확한 전체 상태 (공 속도, 접촉력 포함)           a=[F,v]
- SAC-Partial             : 오차 포함 현재 관측 1개 (공 속도 없음)            a=[F,v]
- SAC-History             : 오차 포함 최근 관측 4개                           a=[F,v]
- SAC-History speed-only  : 위와 같지만 힘은 규칙 최적값 고정 (힘 페널티 동일)  a=[v]
- Rule (F + schedule)     : 튜닝한 고정 힘 + 단계별 속도
- Rule + reactive         : 위 + 관측된 미끄러짐에 감속/힘 증가
- 참고 (Step 1): 4순위 SAC-Joint (가속도 제한/센서 오차 없이 학습) 를 원래 환경과 새 환경(정확한 상태)에서
- 개입: SAC-History 에 과거 3프레임 대신 현재 프레임 복사본을 넣음 (history 를 실제로 쓰는가?)

분석
- 상태 추정 탐침: 운반 중 '실제 공-집게 상대 속도' 를 현재 프레임 vs 최근 4프레임에서 얼마나 예측할 수 있나 (교차검증 R^2)
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from po_task import po_env  # noqa: E402
from common.po_env import PARTIAL_FRAME_DIM  # noqa: E402
from common.runner import EVAL_SEED, evaluate, model_env_kwargs, paired_diff, summarize  # noqa: E402

NPROC = int(os.environ.get("NPROC", 16))
N_EVAL = int(os.environ.get("N_EVAL", 200))
OUT = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
EXP4 = os.path.join(os.path.dirname(HERE), "exp4_force_speed_joint_1126", "models")
RULE = json.load(open(os.path.join(HERE, "chosen_rule.json")))
FRAME = PARTIAL_FRAME_DIM + 1          # + 실제 명령 속도 (가속도 제한)

NAMES = {"full": "SAC-Full (oracle)", "partial": "SAC-Partial", "history": "SAC-History",
         "hist_v": "SAC-History speed-only"}


def sac_jobs(name, seeds, label=None, **spec_extra):
    jobs = []
    for p in sorted(glob.glob(os.path.join(MODELS, f"{name}_s?.zip"))):
        s = os.path.basename(p)[len(name) + 2:-4]
        jobs.append((f"{label or NAMES[name]} s{s}", dict({"kind": "sac", "path": p}, **spec_extra),
                     model_env_kwargs(p), seeds))
    return jobs


def rule_specs():
    base = {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"]}
    return {f"Rule (F={RULE['F']:g} + schedule)": base,
            "Rule + reactive": dict(base, react=RULE["react"]),
            "Rule (F=4 + schedule)": dict(base, F=4.0)}


def group_of(label: str) -> str:
    return re.sub(r" s\d+$", "", label)


def main():
    evals = range(EVAL_SEED, EVAL_SEED + N_EVAL)
    epath = os.path.join(OUT, "main_episodes.csv")
    jobs = []
    for n in NAMES:
        jobs += sac_jobs(n, evals)
    jobs += sac_jobs("history", evals, label="SAC-History (past frames frozen)", freeze_hist=FRAME)
    env_rule = po_env(obs_mode="partial", history=1)
    for lab, spec in rule_specs().items():
        jobs.append((lab, spec, env_rule, evals))
    # Step 1 참고: 4순위 SAC-Joint
    for p in sorted(glob.glob(os.path.join(EXP4, "joint_s?.zip"))):
        s = os.path.basename(p)[len("joint_s"):-4]
        jobs.append((f"(ref) exp4 SAC-Joint, own env s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        jobs.append((f"(ref) exp4 SAC-Joint, zero-shot s{s}", {"kind": "sac", "path": p, "obs_dim": 37},
                     po_env(obs_mode="full"), evals))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_main"))
    df.to_csv(epath, index=False)

    df["group"] = df.label.map(group_of)
    df["force_cost"] = df.task_score - df.ret
    df["time_per_obj"] = df.sim_time / df.acquired.clip(lower=1)
    per_seed = summarize(df)
    per_seed.to_csv(os.path.join(OUT, "main_summary_per_model.csv"))
    # 모델(학습 시드)별 평균 -> 그룹별 평균 ± std
    m = df.groupby(["group", "label"]).agg(ret=("ret", "mean"), task=("task_score", "mean"),
                                           success=("success_rate", "mean"), drops=("drops", "mean"),
                                           time=("sim_time", "mean"), tpo=("time_per_obj", "mean"),
                                           fcost=("force_cost", "mean"), force=("mean_grip_force", "mean"))
    g = m.groupby("group").agg(["mean", "std", "count"])
    tab = pd.DataFrame({
        "return": g[("ret", "mean")], "return_std": g[("ret", "std")], "n_models": g[("ret", "count")],
        "task_score": g[("task", "mean")], "success": g[("success", "mean")], "drops": g[("drops", "mean")],
        "time": g[("time", "mean")], "time_per_obj": g[("tpo", "mean")], "force_cost": g[("fcost", "mean")],
        "mean_force": g[("force", "mean")]}).sort_values("return", ascending=False)
    tab.to_csv(os.path.join(OUT, "main_summary.csv"))
    print(tab.round(2).to_string())

    # ------------------- 짝 비교 (같은 학습 시드 index, 같은 평가 시드) -------------------
    rule = f"Rule (F={RULE['F']:g} + schedule)"
    rows = []

    def add(rq, a, b):
        if (df.label == a).any() and (df.label == b).any():
            mm, lo, hi, n = paired_diff(df, a, b)
            rows.append(dict(rq=rq, a=a, b=b, diff=mm, lo=lo, hi=hi, n=n))
    for s in (0, 1, 2):
        add("RQ1", f"SAC-Partial s{s}", rule)
        add("RQ1", f"SAC-History s{s}", rule)
        add("RQ1", f"SAC-History s{s}", "Rule + reactive")
        add("RQ2", f"SAC-History s{s}", f"SAC-Partial s{s}")
        add("RQ2", f"SAC-History s{s}", f"SAC-History (past frames frozen) s{s}")
        add("Oracle gap", f"SAC-Full (oracle) s{s}", f"SAC-History s{s}")
        add("Oracle gap", f"SAC-Full (oracle) s{s}", rule)
        add("RQ3", f"SAC-History s{s}", f"SAC-History speed-only s{s}")
    pdf = pd.DataFrame(rows)
    pdf.to_csv(os.path.join(OUT, "main_paired.csv"), index=False)
    print("\n" + pdf.round(2).to_string())

    # RQ3 세부: 힘 비용 / 낙하 / 시간 분해
    sub = tab.loc[[x for x in ["SAC-History", "SAC-History speed-only", rule] if x in tab.index],
                  ["return", "task_score", "force_cost", "drops", "time", "mean_force"]]
    print("\n[RQ3 decomposition]\n" + sub.round(2).to_string())

    probe()


def probe():
    """상태 추정 탐침: SAC-History s0 롤아웃(평가 시드 앞 60판)에서 운반 중 관측 -> 실제 상대 속도 회귀."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = os.path.join(MODELS, "history_s0.zip")
    if not os.path.exists(p):
        return
    seeds = range(EVAL_SEED, EVAL_SEED + 60)
    _, tr = evaluate([("probe", {"kind": "sac", "path": p}, model_env_kwargs(p), seeds)], NPROC, record="obs",
                     cache=os.path.join(OUT, "cache_probe"))
    tr = tr[tr.phase.isin(["LIFT", "TRANSPORT", "LOWER"])].dropna(subset=["rv_x"]).reset_index(drop=True)
    ocols = [f"o{i}" for i in range(4 * FRAME)]
    X_hist = tr[ocols].values
    X_cur = X_hist[:, :FRAME]
    # 손으로 만든 속도 추정: (최신 - 직전 측정 위치) / 0.1s  - 집게 속도
    d = (X_hist[:, 6:9] - X_hist[:, FRAME + 6:FRAME + 9]) / (24 / 240.0) - X_hist[:, 3:6]
    X_fd = np.hstack([X_cur, d])
    y = tr[["rv_x", "rv_y", "rv_z"]].values
    groups = tr.seed.values
    res = []
    for nm, X in [("current frame", X_cur), ("current + finite diff", X_fd), ("4-frame history", X_hist)]:
        for mname, mdl in [("ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))),
                           ("mlp", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300,
                                                                                early_stopping=True, random_state=0)))]:
            pred = cross_val_predict(mdl, X, y, cv=GroupKFold(5), groups=groups)
            ss = ((y - pred) ** 2).sum(0)
            r2 = 1 - ss / ((y - y.mean(0)) ** 2).sum(0)
            r2n = 1 - (np.linalg.norm(y - pred, axis=1) ** 2).sum() / (np.linalg.norm(y - y.mean(0), axis=1) ** 2).sum()
            res.append(dict(features=nm, model=mname, r2_x=r2[0], r2_y=r2[1], r2_z=r2[2], r2_all=r2n, n=len(y)))
            print(res[-1], flush=True)
    pd.DataFrame(res).to_csv(os.path.join(OUT, "probe_velocity_r2.csv"), index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        probe()
    else:
        main()
