"""
실험 3 평가: 상위 정책 (물체 선택) 비교. 평가 시드 10000~10199 (200판), 제한 시간 8초.
  상위: PPO-HL (시드 0,1,2) / nearest (원래 기계) / score (점수 높은 것부터) / random / value (튜닝 시드에서 잰
        종류별 성공률·시간을 쓰는 엔지니어 규칙)
  하위: SAC-Grasp (학습에 쓴 것) / 규칙 + servo (학습하지 않은 하위 정책에 그대로 옮기기)
"""
from __future__ import annotations

import glob
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sel_common import LOW, low_kwargs  # noqa: E402
from common.select_env import SelectClawEnv, hl_rule  # noqa: E402
from train_hl import BUDGET  # noqa: E402

N = int(os.environ.get("N_EVAL_HL", 200))
SEED0 = 10000
CAL = pd.read_csv(os.path.join(HERE, "calibrate_summary.csv"))


def make_hl(name, low):
    if name.startswith("ppo"):
        from stable_baselines3 import PPO
        model = PPO.load(name.split(":", 1)[1], device="cpu")
        return lambda obs, env: int(model.predict(obs, deterministic=True)[0])
    if name == "value":
        c = CAL[CAL.low == low].sort_values("k")
        return hl_rule("value", c.p_success.values, c.t_attempt.values)
    return hl_rule(name)


def work(args):
    hl_name, label, low, seeds = args
    env = SelectClawEnv(LOW[low], low_kwargs(), budget=BUDGET)
    pol = make_hl(hl_name, low)
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        ret, done, info = 0.0, False, {}
        while not done:
            obs, r, done, _, info = env.step(pol(obs, env))
            ret += r
        rows.append(dict(label=label, low=low, seed=int(s), ret=ret, score=info["score"], max_score=info["max_score"],
                         acquired=info["acquired"], drops=info["drops"], invalid=info["invalid"],
                         n_choices=len(info["choices"]), first=info["choices"][0] if info["choices"] else -1,
                         choices=" ".join(map(str, info["choices"])),
                         acquired_types=" ".join(map(str, info["acquired_types"]))))
    env.close()
    return rows


def main():
    hls = {"nearest": "nearest", "score": "score-first", "random": "random", "value": "value rule (calibrated)"}
    tasks = []
    seeds = list(range(SEED0, SEED0 + N))
    for low in LOW:
        lab_hl = dict(hls)
        for p in sorted(glob.glob(os.path.join(HERE, "models", "hl_*_s?.zip"))):
            b = os.path.basename(p)[:-4]
            lab_hl[f"ppo:{p}"] = "PPO-HL[" + b[3:] + "]"
        for name, lab in lab_hl.items():
            for i in range(0, N, 25):
                tasks.append((name, lab, low, seeds[i:i + 25]))
    with get_context("fork").Pool(int(os.environ.get("NPROC", 16)), maxtasksperchild=4) as pool:
        df = pd.DataFrame(sum(pool.map(work, tasks), []))
    df.to_csv(os.path.join(HERE, "hl_episodes.csv"), index=False)
    s = df.groupby(["low", "label"]).agg(ret=("ret", "mean"), ret_se=("ret", "sem"), score=("score", "mean"),
                                         acquired=("acquired", "mean"), drops=("drops", "mean"),
                                         invalid=("invalid", "mean"), choices=("n_choices", "mean")).reset_index()
    s.to_csv(os.path.join(HERE, "hl_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.sort_values(["low", "ret"], ascending=[True, False]).round(2).to_string())
    # 같은 시드 짝 비교: PPO-HL 각 시드 - value / nearest / score
    rows = []
    for low in LOW:
        d = df[df.low == low]
        for lab in sorted(d.label.unique()):
            if not lab.startswith("PPO"):
                continue
            for ref in ("value rule (calibrated)", "nearest", "score-first"):
                x = d[d.label == lab].set_index("seed").ret
                y = d[d.label == ref].set_index("seed").ret
                dd = (x - y).dropna()
                m, se = dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd))
                rows.append(dict(low=low, a=lab, b=ref, diff=m, lo=m - 1.96 * se, hi=m + 1.96 * se, n=len(dd)))
    pr = pd.DataFrame(rows)
    pr.to_csv(os.path.join(HERE, "hl_paired.csv"), index=False)
    print(pr.round(2).to_string())


if __name__ == "__main__":
    main()
