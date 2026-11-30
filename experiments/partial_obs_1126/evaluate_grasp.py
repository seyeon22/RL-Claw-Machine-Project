"""
3순위 확장: 집는 위치까지 Agent 가 결정 (계층적: 하강 중 집는 위치 보정 -> 집은 뒤 힘·속도)
================================================================================
- 기계는 공 위로 이동한 뒤 '위치 오차(0~3cm)' 가 섞인 지점으로 내려간다.
- SAC-Grasp 은 하강(DESCEND) 중 (dx, dy) ∈ [-3, 3]cm 로 목표점을 옮길 수 있다 (오차 포함 관측만 봄).
- 비교: SAC-History (보정 없음, 같은 관측), 규칙 (보정 없음), 규칙 + servo (측정된 공 중심을 겨냥)
지표: 기계가 정한 위치의 오차(grasp_err0), 실제로 잡은 순간의 오차(grasp_err), 낙하, 리턴
행동 분석: SAC-Grasp 의 보정량이 '실제 오차' 를 얼마나 상쇄하나 (기울기 1 = 완전 보정)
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
from common.runner import EVAL_SEED, evaluate, model_env_kwargs, paired_diff  # noqa: E402

NPROC = int(os.environ.get("NPROC", 16))
N_EVAL = int(os.environ.get("N_EVAL", 200))
OUT = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
RULE = json.load(open(os.path.join(HERE, "chosen_rule.json")))


def main():
    evals = range(EVAL_SEED, EVAL_SEED + N_EVAL)
    jobs = []
    for name, lab in (("grasp", "SAC-Grasp"), ("history", "SAC-History (no grasp control)")):
        for p in sorted(glob.glob(os.path.join(MODELS, f"{name}_s?.zip"))):
            s = os.path.basename(p)[len(name) + 2:-4]
            jobs.append((f"{lab} s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
    base = {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"]}
    genv = po_env(obs_mode="partial", history=1, grasp_control=True)
    jobs.append(("Rule (no correction)", base, genv, evals))
    jobs.append(("Rule + servo", dict(base, servo=True), genv, evals))
    jobs.append(("Rule + servo + reactive", dict(base, servo=True, react=RULE["react"]), genv, evals))
    df, traj = evaluate(jobs, NPROC, record=True, cache=os.path.join(OUT, "cache_grasp"))
    df["group"] = df.label.map(lambda x: re.sub(r" s\d+$", "", x))
    df.to_csv(os.path.join(OUT, "grasp_episodes.csv"), index=False)
    m = df.groupby(["group", "label"]).agg(ret=("ret", "mean"), task=("task_score", "mean"),
                                           success=("success_rate", "mean"), drops=("drops", "mean"),
                                           e0=("grasp_err0", "mean"), e=("grasp_err", "mean"),
                                           time=("sim_time", "mean"), force=("mean_grip_force", "mean"))
    g = m.groupby("group").agg(["mean", "std"])
    tab = pd.DataFrame({"return": g[("ret", "mean")], "return_std": g[("ret", "std")],
                        "task_score": g[("task", "mean")], "success": g[("success", "mean")],
                        "drops": g[("drops", "mean")], "grasp_err0_mm": 1000 * g[("e0", "mean")],
                        "grasp_err_mm": 1000 * g[("e", "mean")], "time": g[("time", "mean")],
                        "mean_force": g[("force", "mean")]}).sort_values("return", ascending=False)
    tab.to_csv(os.path.join(OUT, "grasp_summary.csv"))
    print(tab.round(2).to_string())

    rows = []
    for s in (0, 1, 2):
        for a, b in ((f"SAC-Grasp s{s}", f"SAC-History (no grasp control) s{s}"),
                     (f"SAC-Grasp s{s}", "Rule + servo"), (f"SAC-Grasp s{s}", "Rule + servo + reactive")):
            if (df.label == a).any() and (df.label == b).any():
                mm, lo, hi, n = paired_diff(df, a, b)
                rows.append(dict(a=a, b=b, diff=mm, lo=lo, hi=hi, n=n))
    for a, b in (("Rule + servo", "Rule (no correction)"),):
        mm, lo, hi, n = paired_diff(df, a, b)
        rows.append(dict(a=a, b=b, diff=mm, lo=lo, hi=hi, n=n))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(os.path.join(OUT, "grasp_paired.csv"), index=False)
    print("\n" + pdf.round(2).to_string())

    # 보정 행동 분석: 하강 중 (보정량) vs -(실제 오차), -(측정 오차)
    d = traj[(traj.phase == "DESCEND") & traj.label.str.startswith(("SAC-Grasp", "Rule + servo"))].dropna(subset=["err_x"])
    out = []
    for lab, gg in d.groupby("label"):
        x = -np.concatenate([gg.err_x.values, gg.err_y.values])
        y = np.concatenate([gg.adj_x.values, gg.adj_y.values])
        slope = float(np.polyfit(x, y, 1)[0])
        r = float(np.corrcoef(x, y)[0, 1])
        resid = 1000 * float(np.sqrt(np.mean((gg.err_x + gg.adj_x) ** 2 + (gg.err_y + gg.adj_y) ** 2)))
        out.append(dict(label=lab, slope_vs_true_err=slope, corr=r, residual_mm=resid,
                        mean_abs_adj_mm=1000 * float(np.mean(np.hypot(gg.adj_x, gg.adj_y))),
                        mean_abs_err_mm=1000 * float(np.mean(np.hypot(gg.err_x, gg.err_y))), n=len(gg)))
    beh = pd.DataFrame(out)
    beh.to_csv(os.path.join(OUT, "grasp_behavior.csv"), index=False)
    print("\n[하강 중 보정량 vs 실제 위치 오차]  slope=1, residual 작을수록 정확한 보정\n" + beh.round(3).to_string())
    # 집은 뒤 힘 전략 (SAC-Grasp vs SAC-History)
    ph = traj[traj.phase.isin(["CLOSE", "LIFT", "TRANSPORT", "LOWER"]) & traj.label.str.startswith("SAC")]
    t1 = ph.assign(group=ph.label.map(lambda x: re.sub(r" s\d+$", "", x))) \
        .groupby(["group", "phase"])[["force", "speed"]].mean().unstack()
    t1.to_csv(os.path.join(OUT, "grasp_force_speed_by_phase.csv"))
    print("\n" + t1.round(2).to_string())


if __name__ == "__main__":
    main()
