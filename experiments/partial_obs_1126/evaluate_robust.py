"""
Step 5: 강건성 평가 (재학습 없음). 학습 조건 = 잡음 5mm, 지연 50ms, 충격 10~25 m/s^2.
  A. 센서 잡음 σ  : 0 / 2.5 / 5 / 10 / 20 mm   (지연 50ms)
  B. 관측 지연    : 0 / 25 / 50 / 100 / 200 ms (잡음 5mm)
  C. 외부 충격    : 없음 / 10~25 / 25~35 / 35~45 m/s^2 (원본 방식, 센서는 학습 조건)
평가 시드 10000~10099 (100판). SAC-Full(oracle) 은 센서를 쓰지 않으므로 C 에서만 평가.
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
from po_task import po_env  # noqa: E402
from common.runner import EVAL_SEED, evaluate, model_env_kwargs  # noqa: E402

NPROC = int(os.environ.get("NPROC", 16))
N_EVAL = int(os.environ.get("N_EVAL_ROBUST", 100))
OUT = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
RULE = json.load(open(os.path.join(HERE, "chosen_rule.json")))

CONDS = {}
for mm in (0, 2.5, 5, 10, 20):
    CONDS[f"A noise={mm}mm"] = dict(obs_noise=mm / 1000)
for ms in (0, 25, 50, 100, 200):
    CONDS[f"B delay={ms}ms"] = dict(obs_delay=ms / 1000)
CONDS["C shock=none"] = dict(push_prob=0.0)
for lo, hi in ((10, 25), (25, 35), (35, 45)):
    CONDS[f"C shock={lo}-{hi}"] = dict(push_accel=(float(lo), float(hi)))

SAC = {"partial": "SAC-Partial", "history": "SAC-History", "hist_v": "SAC-History speed-only",
       "grasp": "SAC-Grasp", "full": "SAC-Full (oracle)"}


def main():
    seeds = range(EVAL_SEED, EVAL_SEED + N_EVAL)
    base = {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"]}
    rules = {f"Rule (F={RULE['F']:g} + schedule)": (base, {}),
             "Rule + reactive": (dict(base, react=RULE["react"]), {}),
             "Rule + servo": (dict(base, servo=True), dict(grasp_control=True))}
    jobs = []
    for cn, over in CONDS.items():
        for name, lab in SAC.items():
            if name == "full" and not cn.startswith("C"):
                continue
            for p in sorted(glob.glob(os.path.join(MODELS, f"{name}_s?.zip"))):
                s = os.path.basename(p)[len(name) + 2:-4]
                jobs.append((f"{cn}|{lab} s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p, over), seeds))
        for lab, (spec, envx) in rules.items():
            jobs.append((f"{cn}|{lab}", spec, po_env(obs_mode="partial", history=1, **envx, **over), seeds))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_robust"))
    df["cond"] = df.label.str.split("|").str[0]
    df["policy"] = df.label.str.split("|").str[1]
    df["group"] = df.policy.map(lambda x: re.sub(r" s\d+$", "", x))
    df.to_csv(os.path.join(OUT, "robust_episodes.csv"), index=False)
    m = df.groupby(["cond", "group", "policy"]).agg(ret=("ret", "mean"), drops=("drops", "mean"),
                                                    success=("success_rate", "mean")).reset_index()
    g = m.groupby(["cond", "group"]).agg(ret=("ret", "mean"), ret_std=("ret", "std"), drops=("drops", "mean"),
                                         success=("success", "mean"), n_models=("ret", "size")).reset_index()
    g.to_csv(os.path.join(OUT, "robust_summary.csv"), index=False)
    piv = g.pivot(index="group", columns="cond", values="ret")[list(CONDS)]
    piv.to_csv(os.path.join(OUT, "robust_return_table.csv"))
    pd.set_option("display.width", 250)
    for pre in "ABC":
        print(piv[[c for c in CONDS if c.startswith(pre)]].round(1).to_string(), "\n")


if __name__ == "__main__":
    main()
