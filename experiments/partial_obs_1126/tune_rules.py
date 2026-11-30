"""
Step 1. 규칙 기반 힘·속도 정책 튜닝 (튜닝 시드 200~249, 50판). 평가 시드와 분리.
  1) 고정 힘 F x 단계별 속도 격자  -> 최고 조합 = 'Rule (F + schedule)'
  2) 그 조합에 '관측된 미끄러짐 반응' (감속 + 힘 증가) 격자 -> 'Rule + reactive'
결과: results/rule_grid_tune.csv, results/react_grid_tune.csv, chosen_rule.json
"""

from __future__ import annotations

import itertools
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from po_task import po_env  # noqa: E402
from common.runner import TUNE_SEED, evaluate, summarize  # noqa: E402

NPROC = int(os.environ.get("NPROC", 8))
OUT = os.path.join(HERE, "results")
SPEEDS = {"base": dict(lift_v0=0.25, lift_v1=0.5, lift_ramp=0.4, trans_v0=0.5, v_transport=0.6),
          "mid": dict(lift_v0=0.25, lift_v1=0.8, lift_ramp=0.4, trans_v0=0.6, v_transport=0.8),
          "fast": dict(lift_v0=0.3, lift_v1=0.7, lift_ramp=0.4, trans_v0=0.6, v_transport=0.8),
          "faster": dict(lift_v0=0.4, lift_v1=0.9, lift_ramp=0.4, trans_v0=0.8, v_transport=1.0)}
FORCES = (4.0, 5.0, 6.0, 7.0, 8.0, 10.0)
ENV = po_env(obs_mode="partial", history=1)


def main():
    tune = range(TUNE_SEED, TUNE_SEED + 50)
    jobs = [(f"F={F:g}|{sn}", {"kind": "po_rule", "F": F, "speeds": sp}, ENV, tune)
            for sn, sp in SPEEDS.items() for F in FORCES]
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_tune_grid"))
    g = summarize(df)
    g.to_csv(os.path.join(OUT, "rule_grid_tune.csv"))
    print(g[["return", "task_score", "success", "drops", "time", "grip_force"]].round(2).to_string())
    best = g["return"].idxmax()
    F_best = float(best.split("|")[0][2:])
    sn = best.split("|")[1]
    print("best:", best)

    jobs = []
    for th, vs, dF, hold in itertools.product((0.015, 0.02, 0.03, 0.04), (0.2, 0.4), (0.0, 2.0, 4.0), (0.3, 0.6)):
        r = dict(thresh=th, v_slow=vs, dF=dF, hold=hold)
        jobs.append((f"react th={th} vs={vs} dF={dF} hold={hold}",
                     {"kind": "po_rule", "F": F_best, "speeds": SPEEDS[sn], "react": r}, ENV, tune))
    df2, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_tune_react"))
    g2 = summarize(df2)
    g2.to_csv(os.path.join(OUT, "react_grid_tune.csv"))
    print(g2[["return", "task_score", "success", "drops", "time", "grip_force"]].head(15).round(2).to_string())
    rb = g2["return"].idxmax()
    kv = dict(x.split("=") for x in rb.split()[1:])
    react = dict(thresh=float(kv["th"]), v_slow=float(kv["vs"]), dF=float(kv["dF"]), hold=float(kv["hold"]))
    out = dict(F=F_best, speeds_name=sn, speeds=SPEEDS[sn], react=react,
               tune_return=dict(rule=float(g.loc[best, "return"]), reactive=float(g2.loc[rb, "return"])))
    json.dump(out, open(os.path.join(HERE, "chosen_rule.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
