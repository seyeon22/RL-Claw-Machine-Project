"""
추가 분해 실험: Oracle 과의 차이는 '정보가 빠져서' 인가, '잡음·지연 때문' 인가?
- SAC-Partial-clean / SAC-History-clean : 공 속도·접촉력은 없지만 공 위치는 정확 (잡음 0, 지연 0) 으로 학습/평가
- 같은 평가 시드 10000~10199 에서 Oracle, 잡음 학습 모델(본 실험)과 짝 비교
  (물리는 시드로만 정해지고 관측 잡음은 별도 RNG 라서, 센서 설정이 달라도 같은 시드면 같은 물체 배치/충격/위치 오차)
"""

from __future__ import annotations

import glob
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import po_task  # noqa: E402,F401  (sys.path 설정)
from common.runner import EVAL_SEED, evaluate, model_env_kwargs, paired_diff  # noqa: E402

NPROC = int(os.environ.get("NPROC", 16))
N_EVAL = int(os.environ.get("N_EVAL", 200))
OUT = os.path.join(HERE, "results")
MODELS = os.path.join(HERE, "models")
NAMES = {"partial_clean": "SAC-Partial-clean", "history_clean": "SAC-History-clean"}


def main():
    evals = range(EVAL_SEED, EVAL_SEED + N_EVAL)
    jobs = []
    for n, lab in NAMES.items():
        for p in sorted(glob.glob(os.path.join(MODELS, f"{n}_s?.zip"))):
            s = os.path.basename(p)[len(n) + 2:-4]
            jobs.append((f"{lab} s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
            # 깨끗하게 학습한 모델을 잡음 5mm / 지연 50ms 센서에 넣으면?
            jobs.append((f"{lab} -> noisy sensor s{s}", {"kind": "sac", "path": p},
                         model_env_kwargs(p, dict(obs_noise=0.005, obs_delay=0.05)), evals))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_clean"))
    main_df = pd.read_csv(os.path.join(OUT, "main_episodes.csv"))
    df = pd.concat([df, main_df[main_df.label.str.match(r"^(SAC-Full \(oracle\)|SAC-Partial|SAC-History) s\d$")]])
    df["group"] = df.label.map(lambda x: re.sub(r" s\d+$", "", x))
    df.to_csv(os.path.join(OUT, "clean_episodes.csv"), index=False)
    m = df.groupby(["group", "label"]).agg(ret=("ret", "mean"), drops=("drops", "mean"),
                                           task=("task_score", "mean"), time=("sim_time", "mean"))
    g = m.groupby("group").agg(["mean", "std"])
    tab = pd.DataFrame({"return": g[("ret", "mean")], "return_std": g[("ret", "std")],
                        "task_score": g[("task", "mean")], "drops": g[("drops", "mean")],
                        "time": g[("time", "mean")]}).sort_values("return", ascending=False)
    tab.to_csv(os.path.join(OUT, "clean_summary.csv"))
    print(tab.round(2).to_string())
    rows = []
    for s in (0, 1, 2):
        for a, b in ((f"SAC-Full (oracle) s{s}", f"SAC-Partial-clean s{s}"),
                     (f"SAC-Full (oracle) s{s}", f"SAC-History-clean s{s}"),
                     (f"SAC-History-clean s{s}", f"SAC-Partial-clean s{s}"),
                     (f"SAC-Partial-clean s{s}", f"SAC-Partial s{s}"),
                     (f"SAC-History-clean s{s}", f"SAC-History s{s}")):
            if (df.label == a).any() and (df.label == b).any():
                mm, lo, hi, n = paired_diff(df, a, b)
                rows.append(dict(a=a, b=b, diff=mm, lo=lo, hi=hi, n=n))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(os.path.join(OUT, "clean_paired.csv"), index=False)
    print("\n" + pdf.round(2).to_string())


if __name__ == "__main__":
    main()
