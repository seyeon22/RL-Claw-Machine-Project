"""
왜 history 가 공 속도 추정에 도움이 안 되나? (evaluate_main.py probe 의 롤아웃을 다시 분석)
- 운반 중(LIFT/TRANSPORT/LOWER) 실제 공-집게 상대 속도의 분포와 0.1초 자기상관
- 측정 위치 차분(0.1초)으로 만든 속도 추정치와 실제 값의 상관
- 센서 잡음만으로 생기는 차분 속도 잡음 바닥 = sqrt(2) * σ / 0.1s
결과: results/probe_diagnosis.csv
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FRAME = 33
SIGMA, DT = 0.005, 0.1


def main():
    tr = pd.read_json(os.path.join(OUT, "cache_probe.traj.jsonl"), lines=True)
    c = tr[tr.phase.isin(["LIFT", "TRANSPORT", "LOWER"])].dropna(subset=["rv_x"]).sort_values(["seed", "step"])
    d = (c[[f"o{i}" for i in (9, 10, 11)]].values - c[[f"o{FRAME + i}" for i in (9, 10, 11)]].values) / 10 / DT
    rows = []
    for j, k in enumerate(["rv_x", "rv_y", "rv_z"]):
        v = c[k].values
        rows.append(dict(axis=k[-1], std=v.std(), p50=np.percentile(np.abs(v), 50), p90=np.percentile(np.abs(v), 90),
                         p99=np.percentile(np.abs(v), 99), p999=np.percentile(np.abs(v), 99.9),
                         frac_above_noise_floor=float(np.mean(np.abs(v) > np.sqrt(2) * SIGMA / DT)),
                         lag1_autocorr=float(c.groupby("seed")[k].apply(lambda s: s.autocorr(1)).mean()),
                         corr_finite_diff=float(np.corrcoef(d[:, j], v)[0, 1]), n=len(v)))
    df = pd.DataFrame(rows)
    df["noise_floor"] = np.sqrt(2) * SIGMA / DT
    df.to_csv(os.path.join(OUT, "probe_diagnosis.csv"), index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
