"""
Step 0. '지연 0ms 에서 오히려 나빠지는' 현상이 구현 문제인지 확인 (재학습 없음).

A. 센서 단위 테스트 (잡음 0, 규칙 정책 5판): 지연 d 일 때 측정 위치 - 현재 실제 위치 오차를 단계별로.
   d=0 이면 모든 단계에서 0 이어야 한다. d>0 이면 운반 중 오차 ≈ |집게 속도| x d 여야 한다 (회귀 기울기 = d).
B. 관측-행동 순서: step(a_t) 가 돌려준 관측의 집게 위치 = 그 시점의 실제 집게 위치, 명령 속도 = a_t 의 속도.
C. 개입: 기존 SAC (partial_obs_1126, 50ms 로 학습) 를
     지연 50ms (학습) / 지연 0ms / 지연 0ms + '1차 지연 근사' (현재 위치 - 공 속도 x 50ms)
   에서 평가. 1차 근사로 성능이 돌아오면 -> 정책이 '집게가 움직이면 공이 뒤처져 보이는' 체계적 오프셋에 맞춰져 있다는 뜻.
D. 행동 비교: SAC-History 가 지연 0 / 50ms 에서 단계별로 고르는 힘·속도.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lat_task import PO_MODELS, lat_env  # noqa: E402
from common.runner import EVAL_SEED, _get_env, evaluate, model_env_kwargs, paired_diff  # noqa: E402
from common.po_policies import po_rule_policy  # noqa: E402

NPROC = int(os.environ.get("NPROC", 4))
N_EVAL = int(os.environ.get("N_EVAL_VERIFY", 100))
OUT = os.path.join(HERE, "results")
RULE = json.load(open(os.path.join(os.path.dirname(PO_MODELS), "chosen_rule.json")))


def sensor_test():
    rows, fits = [], []
    pol = po_rule_policy(RULE["F"], RULE["speeds"])
    order_err = []
    for d in (0.0, 0.025, 0.05, 0.1, 0.2):
        env = _get_env(lat_env(obs_mode="partial", history=1, obs_noise=0.0, obs_delay=d))
        e_ph, xs, ys = {}, [], []
        for s in range(5):
            obs, _ = env.reset(seed=300 + s)
            while True:
                a = pol(obs, env)
                obs, r, te, tr, info = env.step(a)
                # B: 관측-행동 순서
                order_err.append(max(float(np.abs(obs[0:3] - env.ctrl.hand_pos()).max()),
                                     abs(float(obs[27]) - (env.last_speed - env.v_min) / (env.v_max - env.v_min))))
                if te or tr:
                    break
                if env.target is None or env.last_meas is None or env.phase == "RELEASE":
                    continue    # RELEASE: 획득한 공은 배출구 밖 선반으로 순간이동 -> 비교 의미 없음
                err = env.last_meas - env._obj_pose(env.target)[0]
                e_ph.setdefault(env.phase, []).append(float(np.linalg.norm(err)) * 1000)
                if env.phase == "TRANSPORT":
                    xs.append(float(np.linalg.norm(env.ctrl.hand_vel())))
                    ys.append(float(np.linalg.norm(err)))
        for ph, v in e_ph.items():
            rows.append(dict(delay_ms=d * 1000, phase=ph, err_mean_mm=np.mean(v), err_max_mm=np.max(v), n=len(v)))
        xs, ys = np.array(xs), np.array(ys)
        slope = float(np.dot(xs, ys) / max(np.dot(xs, xs), 1e-12))
        fits.append(dict(delay_ms=d * 1000, slope_err_vs_hand_speed_s=slope, r=float(np.corrcoef(xs, ys)[0, 1]) if ys.std() > 0 else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "verify_sensor_error.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(OUT, "verify_lag_slope.csv"), index=False)
    print(df.pivot(index="delay_ms", columns="phase", values="err_mean_mm").round(2).to_string())
    print(pd.DataFrame(fits).round(4).to_string())
    print(f"B. 관측-행동 순서 최대 오차: {max(order_err):.2e}")
    json.dump(dict(order_max_err=max(order_err)), open(os.path.join(OUT, "verify_order.json"), "w"))


CONDS = {"delay=50ms (train)": dict(obs_delay=0.05), "delay=0ms": dict(obs_delay=0.0),
         "delay=0ms + lag approx 50ms": dict(obs_delay=0.0, fake_lag=0.05)}
MODELS = {"partial": "SAC-Partial", "history": "SAC-History", "grasp": "SAC-Grasp"}


def intervention():
    seeds = range(EVAL_SEED, EVAL_SEED + N_EVAL)
    jobs = []
    for cn, over in CONDS.items():
        for name, lab in MODELS.items():
            for p in sorted(glob.glob(os.path.join(PO_MODELS, f"{name}_s?.zip"))):
                s = os.path.basename(p)[len(name) + 2:-4]
                jobs.append((f"{cn}|{lab} s{s}", {"kind": "sac", "path": p},
                             model_env_kwargs(p, dict(env="latency", **over)), seeds))
    df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_verify"))
    df["cond"] = df.label.str.split("|").str[0]
    df["policy"] = df.label.str.split("|").str[1]
    df.to_csv(os.path.join(OUT, "verify_episodes.csv"), index=False)
    m = df.groupby(["policy", "cond"]).agg(ret=("ret", "mean"), drops=("drops", "mean"),
                                          success=("success_rate", "mean"), time=("sim_time", "mean"),
                                          force=("mean_grip_force", "mean")).reset_index()
    m.to_csv(os.path.join(OUT, "verify_intervention.csv"), index=False)
    print(m.pivot(index="policy", columns="cond", values="ret").round(1).to_string())
    pr = []
    for pol in df.policy.unique():
        for a, b in (("delay=0ms", "delay=50ms (train)"), ("delay=0ms + lag approx 50ms", "delay=50ms (train)"),
                     ("delay=0ms + lag approx 50ms", "delay=0ms")):
            mm, lo, hi, n = paired_diff(df, f"{a}|{pol}", f"{b}|{pol}")
            pr.append(dict(policy=pol, a=a, b=b, diff=mm, lo=lo, hi=hi, n=n))
    pr = pd.DataFrame(pr)
    pr.to_csv(os.path.join(OUT, "verify_paired.csv"), index=False)
    print(pr.round(2).to_string())


def behaviour():
    p = os.path.join(PO_MODELS, "history_s0.zip")
    jobs = [(f"{cn}|SAC-History s0", {"kind": "sac", "path": p}, model_env_kwargs(p, dict(env="latency", **over)),
             range(EVAL_SEED, EVAL_SEED + 40)) for cn, over in CONDS.items()]
    _, tdf = evaluate(jobs, NPROC, record=True, cache=os.path.join(OUT, "cache_verify_traj"))
    tdf["cond"] = tdf.label.str.split("|").str[0]
    b = tdf.groupby(["cond", "phase"]).agg(speed=("speed", "mean"), force=("force", "mean"),
                                           drops=("drop", "sum"), n=("speed", "size")).reset_index()
    b.to_csv(os.path.join(OUT, "verify_behaviour_by_phase.csv"), index=False)
    print(b.pivot(index="phase", columns="cond", values="speed").round(3).to_string())
    print(b.pivot(index="phase", columns="cond", values="force").round(2).to_string())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["sensor", "intervention", "behaviour"]
    if "sensor" in which:
        sensor_test()
    if "intervention" in which:
        intervention()
    if "behaviour" in which:
        behaviour()
