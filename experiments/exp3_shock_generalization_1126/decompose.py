"""
3순위 보조: SAC-Full 의 이득이 '충격' 대응에서 오는지 '집는 위치 오차' 대응에서 오는지 분해 (2x2)
  충격 {없음, 학습 수준(원본 방식)} x 위치 오차 {0, 0~3cm}
evaluate.py 에서 '충격 없음' 에서도 SAC-Full 이 규칙보다 +20 높게 나와서 추가함.
평가 시드 10000~10099 (100판)
"""

from __future__ import annotations

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from common.runner import BASE_TASK, EVAL_EPISODES, EVAL_SEED, evaluate, model_env_kwargs  # noqa: E402
from common.policies import SCHEDULE_TUNED  # noqa: E402

NPROC = int(os.environ.get("NPROC", 4))
OUT = os.path.join(HERE, "results")
EXP1 = os.path.join(os.path.dirname(HERE), "exp1_state_ablation_1126")

CONDS = {"shock O / offset O": dict(push_prob=0.5, grasp_offset=0.03),
         "shock O / offset X": dict(push_prob=0.5, grasp_offset=0.0),
         "shock X / offset O": dict(push_prob=0.0, grasp_offset=0.03),
         "shock X / offset X": dict(push_prob=0.0, grasp_offset=0.0)}


def main():
    evals = range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)
    pols = []
    for s in (0, 1, 2):
        for kind, grp in (("full", "SAC-Full"), ("phase", "SAC-Phase")):
            p = os.path.join(EXP1, "models", f"{kind}_s{s}.zip")
            pols.append((f"{grp} s{s}", grp, {"kind": "sac", "path": p}, p))
    pols.append(("Schedule rule (tuned)", "Schedule rule (tuned)", SCHEDULE_TUNED, None))
    jobs, meta = [], {}
    for name, grp, spec, mp in pols:
        for cn, ov in CONDS.items():
            kw = model_env_kwargs(mp, ov) if mp else dict(BASE_TASK, **ov)
            lab = f"{name}||{cn}"
            meta[lab] = (grp, cn)
            jobs.append((lab, spec, kw, evals))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_decompose"))
    df[["group", "cond"]] = pd.DataFrame(df.label.map(meta).tolist(), index=df.index)
    df.to_csv(os.path.join(OUT, "decompose_episodes.csv"), index=False)
    t = df.groupby(["group", "cond"])["ret"].mean().unstack()[list(CONDS)]
    t.loc["SAC-Full - Schedule"] = t.loc["SAC-Full"] - t.loc["Schedule rule (tuned)"]
    t.loc["SAC-Full - SAC-Phase"] = t.loc["SAC-Full"] - t.loc["SAC-Phase"]
    t.to_csv(os.path.join(OUT, "decompose_return.csv"))
    print("[return]\n" + t.round(1).to_string())
    d = df.groupby(["group", "cond"])["drops"].mean().unstack()[list(CONDS)]
    print("\n[drops per episode]\n" + d.round(2).to_string())
    tm = df.groupby(["group", "cond"])["sim_time"].mean().unstack()[list(CONDS)]
    print("\n[time]\n" + tm.round(1).to_string())


if __name__ == "__main__":
    main()
