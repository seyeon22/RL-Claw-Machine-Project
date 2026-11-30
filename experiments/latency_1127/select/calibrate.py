"""실험 3 준비: 물체 종류별 1회 시도 성공률 / 시도 시간 (제한 시간 없이 무작위 순서로 모든 물체 시도). 튜닝 시드 200~."""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sel_common import LOW, low_kwargs  # noqa: E402
from common.select_env import TYPES, SelectClawEnv, hl_rule  # noqa: E402

N = int(os.environ.get("N_CAL", 60))


def work(args):
    low, seeds = args
    env = SelectClawEnv(LOW[low], low_kwargs(), budget=1e9)
    pol = hl_rule("random")
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done = False
        while not done:
            k = pol(obs, env)
            t0, acq0, d0 = env.t(), env.low.acquired[k], env.low.stats["drops"]
            obs, r, done, _, info = env.step(k)
            rows.append(dict(low=low, seed=s, k=k, type=TYPES[k][0], success=int(env.low.acquired[k] and not acq0),
                             drop=env.low.stats["drops"] - d0, dt=env.t() - t0))
    env.close()
    return rows


if __name__ == "__main__":
    tasks = [(low, list(range(200 + i, 200 + N, 6))) for low in LOW for i in range(6)]
    with get_context("fork").Pool(int(os.environ.get("NPROC", 4))) as pool:
        rows = sum(pool.map(work, tasks), [])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "calibrate_attempts.csv"), index=False)
    s = df.groupby(["low", "k", "type"]).agg(p_success=("success", "mean"), drop=("drop", "mean"),
                                             t_attempt=("dt", "mean"), n=("dt", "size")).reset_index()
    s.to_csv(os.path.join(HERE, "calibrate_summary.csv"), index=False)
    print(s.round(3).to_string())
