"""
실험 1 (지연 Randomization) + 실험 2 (위치 예측) 평가. 재학습 없음, 학습 시드별로 따로 평가.

조건
  고정 지연   : 0 / 25 / 50 / 100 / 150 / 200 ms, 그리고 300 ms (모든 모델이 학습하지 않은 지연)
  에피소드마다: U(0,50) / U(0,100) / U(0,200) ms
  관측마다    : U(0,100) / U(0,200) / U(0,300) ms  (jitter, jit_hard 외에는 학습하지 않은 조건)
잡음 5mm, 충격 10~25, 위치 오차 0~3cm 는 학습과 같다.
평가 시드: 핵심 조건 (MAIN) 은 10000~10199 (200판), 나머지는 10000~10099 (100판).
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lat_task import PO_MODELS, lat_env  # noqa: E402
from common.runner import EVAL_SEED, evaluate, model_env_kwargs, paired_diff  # noqa: E402

NPROC = int(os.environ.get("NPROC", 18))
OUT = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
RULE = json.load(open(os.path.join(os.path.dirname(PO_MODELS), "chosen_rule.json")))

CONDS = {}
for ms in (0, 25, 50, 100, 150, 200, 300):
    CONDS[f"fixed {ms}ms"] = dict(delay_range=None, obs_delay=ms / 1000)
for hi in (50, 100, 200):
    CONDS[f"episode U(0,{hi})"] = dict(delay_range=(0.0, hi / 1000), delay_mode="episode")
for hi in (100, 200, 300):
    CONDS[f"frame U(0,{hi})"] = dict(delay_range=(0.0, hi / 1000), delay_mode="frame")
MAIN = ["fixed 50ms", "fixed 300ms", "episode U(0,200)", "frame U(0,200)"]

# 모델 이름 -> (표시 이름, 모델 폴더)
SAC = {
    "partial": ("SAC-Fixed (1 frame, 50ms)", PO_MODELS),
    "history": ("SAC-History (4 frames, 50ms)", PO_MODELS),
    "rd_easy": ("SAC-RandomDelay Easy U(0,50)", MODELS),
    "rd_med": ("SAC-RandomDelay Medium U(0,100)", MODELS),
    "rd_hard": ("SAC-RandomDelay Hard U(0,200)", MODELS),
    "rd_hard_p1": ("SAC-RandomDelay Hard, 1 frame", MODELS),
    "da_hard": ("SAC-DelayAware (4 frames)", MODELS),
    "da_hard_p1": ("SAC-DelayAware (1 frame)", MODELS),
    "jit_hard": ("SAC-Jitter U(0,200) per frame", MODELS),
    "pred_cv": ("SAC-Predictive (const. velocity)", MODELS),
    "pred_hand": ("SAC-Predictive (gripper motion)", MODELS),
    "noise_only": ("SAC-NoDelay (1 frame, 0ms)", MODELS),
}

# 짝 비교 (a, b) : 같은 학습 시드끼리, 같은 평가 시드끼리
PAIRS = [
    ("rd_hard", "history", "RQ4: RandomDelay - Fixed (History)"),
    ("rd_hard_p1", "partial", "RandomDelay - Fixed (1 frame)"),
    ("rd_hard", "rd_hard_p1", "History value under random delay"),
    ("da_hard", "rd_hard", "DelayAware - RandomDelay (4 frames)"),
    ("da_hard_p1", "rd_hard_p1", "DelayAware - RandomDelay (1 frame)"),
    ("jit_hard", "rd_hard", "Jitter-trained - episode-trained"),
    ("pred_hand", "rd_hard_p1", "Predictive(gripper) - Partial"),
    ("pred_hand", "rd_hard", "Predictive(gripper) - History"),
    ("pred_hand", "da_hard_p1", "Predictive(gripper) - DelayAware(1f)"),
    ("pred_cv", "rd_hard_p1", "Predictive(cv) - Partial"),
    ("pred_hand", "noise_only", "Predictive(gripper) - NoDelay"),
    ("rd_hard", "rd_easy", "Hard - Easy range"),
    ("rd_med", "rd_easy", "Medium - Easy range"),
]


def main():
    jobs = []
    for cn, over in CONDS.items():
        n = 200 if cn in MAIN else 100
        seeds = range(EVAL_SEED, EVAL_SEED + n)
        ov = dict(env="latency", **over)
        for name, (lab, folder) in SAC.items():
            for p in sorted(glob.glob(os.path.join(folder, f"{name}_s?.zip"))):
                s = os.path.basename(p)[len(name) + 2:-4]
                jobs.append((f"{cn}|{name} s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p, ov), seeds))
        base = {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"]}
        jobs.append((f"{cn}|rule", base, lat_env(obs_mode="partial", history=1, **over), seeds))
        jobs.append((f"{cn}|rule_react", dict(base, react=RULE["react"]),
                     lat_env(obs_mode="partial", history=1, **over), seeds))
    # Oracle: 공 위치를 정확히 보므로 지연과 무관 -> 한 번만
    for p in sorted(glob.glob(os.path.join(PO_MODELS, "full_s?.zip"))):
        s = os.path.basename(p)[5:-4]
        jobs.append((f"oracle|full s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p),
                     range(EVAL_SEED, EVAL_SEED + 200)))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_latency"))
    df["cond"] = df.label.str.split("|").str[0]
    df["policy"] = df.label.str.split("|").str[1]
    df["model"] = df.policy.map(lambda x: re.sub(r" s\d+$", "", x))
    df.to_csv(os.path.join(OUT, "latency_episodes.csv"), index=False)

    m = df.groupby(["cond", "model", "policy"]).agg(ret=("ret", "mean"), drops=("drops", "mean"),
                                                    success=("success_rate", "mean"), time=("sim_time", "mean"),
                                                    force=("mean_grip_force", "mean")).reset_index()
    m.to_csv(os.path.join(OUT, "latency_per_seed.csv"), index=False)
    g = m.groupby(["cond", "model"]).agg(ret=("ret", "mean"), ret_std=("ret", "std"), ret_min=("ret", "min"),
                                         drops=("drops", "mean"), success=("success", "mean"),
                                         n_models=("ret", "size")).reset_index()
    g.to_csv(os.path.join(OUT, "latency_summary.csv"), index=False)
    piv = g.pivot(index="model", columns="cond", values="ret")
    piv = piv[[c for c in list(CONDS) + ["oracle"] if c in piv.columns]]
    piv.to_csv(os.path.join(OUT, "latency_return_table.csv"))
    pd.set_option("display.width", 300)
    print(piv.round(1).to_string(), "\n")

    rows = []
    for cn in CONDS:
        for a, b, desc in PAIRS:
            for s in range(3):
                la, lb = f"{cn}|{a} s{s}", f"{cn}|{b} s{s}"
                if (df.label == la).any() and (df.label == lb).any():
                    mm, lo, hi, n = paired_diff(df, la, lb)
                    rows.append(dict(cond=cn, a=a, b=b, desc=desc, seed=s, diff=mm, lo=lo, hi=hi, n=n))
    pr = pd.DataFrame(rows)
    pr.to_csv(os.path.join(OUT, "latency_paired.csv"), index=False)
    if len(pr):
        pr["txt"] = pr.apply(lambda r: f"{r['diff']:+.1f} [{r.lo:+.1f},{r.hi:+.1f}]", axis=1)
        print(pr[pr.cond.isin(MAIN)].pivot_table(index=["desc", "cond"], columns="seed", values="txt",
                                                  aggfunc="first").to_string())


if __name__ == "__main__":
    main()
