"""
3순위 실험: 외부 충격 강도별 일반화 성능 (재학습 없음, 1순위 실험의 모델 사용)
================================================================================
강도   : none(충격 없음) / train 10~25 (학습 환경) / hard 25~35 / extreme 35~45  [m/s^2, 힘 = 공 질량 x 가속도]
프로토콜
  A "time"     : 원본 방식. 집은 뒤 0.1~2.5초 사이 시각에 충격 (2번 시도 x 확률 0.5)
                 -> 빨리 운반을 끝내는 정책은 충격을 덜 받는다 (노출 차이)
  B "progress" : 노출 통제. 운반 1회당 정확히 1번, 운반 경로(LIFT+TRANSPORT) 진행률 15~85% 지점에서 충격
                 -> 속도와 무관하게 운반당 충격 수가 같다. '충격에 잘 버티는가' 만 비교
지표: 리턴, 성공률, 운반당 낙하, 운반당 충격 수, 충격 1회당 '1초 안에 낙하' 확률
평가 시드 10000~10099 (100판), 모든 정책이 같은 시드
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from common.runner import BASE_TASK, EVAL_EPISODES, EVAL_SEED, evaluate, model_env_kwargs, summarize  # noqa: E402
from common.policies import REACTIVE_TUNED, SCHEDULE_TUNED  # noqa: E402

NPROC = int(os.environ.get("NPROC", 4))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
EXP1 = os.path.join(os.path.dirname(HERE), "exp1_state_ablation_1126")
SEEDS = (0, 1, 2)

LEVELS = {"none": None, "train 10-25": (10.0, 25.0), "hard 25-35": (25.0, 35.0), "extreme 35-45": (35.0, 45.0)}
PROTOCOLS = {"A_time": dict(push_mode="time", push_prob=0.5, push_count=2),
             "B_progress": dict(push_mode="progress", push_prob=1.0, push_count=1)}


def conditions():
    for lv, acc in LEVELS.items():
        if acc is None:
            yield "none", lv, dict(push_prob=0.0)
            continue
        for pr, kw in PROTOCOLS.items():
            yield pr, lv, dict(kw, push_accel=acc)


def policies():
    """(이름, 그룹, 스펙, 모델 경로 or None)"""
    out = []
    for s in SEEDS:
        for kind, grp in (("full", "SAC-Full"), ("phase", "SAC-Phase")):
            p = os.path.join(EXP1, "models", f"{kind}_s{s}.zip")
            if os.path.exists(p):
                out.append((f"{grp} s{s}", grp, {"kind": "sac", "path": p}, p))
    grid = pd.read_csv(os.path.join(EXP1, "results", "smooth_grid_tune.csv"))
    tables = json.load(open(os.path.join(EXP1, "results", "mimic_tables.json")))

    def best(base):
        r = grid[grid.base == base].sort_values("return", ascending=False).iloc[0]
        return float(r["up"].split("=")[1]), float(r["down"].split("=")[1])
    for k, t in tables.items():
        up, down = best(f"mimic_{k}")
        out.append((f"Mimic smooth ({k})", "Mimic(SAC-Full) smooth",
                    {"kind": "rate", "base": {"kind": "table", "table": t, "bin_dt": 0.1}, "up": up, "down": down}, None))
    up, down = best("schedule")
    out += [("Schedule rule (tuned)", "Schedule rule (tuned)", SCHEDULE_TUNED, None),
            ("Schedule rule + smooth", "Schedule rule + smooth",
             {"kind": "rate", "base": SCHEDULE_TUNED, "up": up, "down": down}, None),
            ("Reactive rule (tuned)", "Reactive rule (tuned)", REACTIVE_TUNED, None),
            ("Empty 1.0 / carry 0.2", "Empty 1.0 / carry 0.2", {"kind": "phase_rule", "v_empty": 1.0, "v_carry": 0.2}, None),
            ("Fixed v=0.2", "Fixed v=0.2", {"kind": "fixed", "v": 0.2}, None)]
    return out


def main():
    path = os.path.join(OUT, "episodes.csv")
    evals = range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)
    if not os.path.exists(path):
        jobs, meta = [], {}
        for name, grp, spec, mp in policies():
            for pr, lv, ov in conditions():
                env_kw = model_env_kwargs(mp, ov) if mp else dict(BASE_TASK, **ov)
                lab = f"{name}||{pr}||{lv}"
                meta[lab] = (name, grp, pr, lv)
                jobs.append((lab, spec, env_kw, evals))
        df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_eval"))
        df[["policy", "group", "protocol", "level"]] = pd.DataFrame(df.label.map(meta).tolist(), index=df.index)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)

    s = summarize(df).reset_index()
    s[["policy", "protocol", "level"]] = s.label.str.split(r"\|\|", expand=True)
    s.to_csv(os.path.join(OUT, "summary_by_policy.csv"), index=False)

    # 그룹(시드 평균) x 조건
    gm = df.groupby(["group", "protocol", "level"]).agg(
        ret=("ret", "mean"), success=("success_rate", "mean"), drops=("drops", "mean"),
        time=("sim_time", "mean"), pushes=("pushes", "sum"), carries=("carries", "sum"),
        shock_drops=("shock_drops", "sum")).reset_index()
    gm["push_per_carry"] = gm.pushes / gm.carries
    gm["drop_per_carry"] = df.groupby(["group", "protocol", "level"])["drops"].sum().values / gm.carries
    gm["shock_drop_per_push"] = gm.shock_drops / gm.pushes.clip(lower=1)
    # 시드 간 표준편차 (SAC 처럼 시드가 여러 개인 그룹)
    seedret = df.groupby(["group", "policy", "protocol", "level"])["ret"].mean().reset_index()
    gm = gm.merge(seedret.groupby(["group", "protocol", "level"])["ret"].std().rename("ret_seed_std").reset_index(),
                  on=["group", "protocol", "level"], how="left")
    gm.to_csv(os.path.join(OUT, "summary_by_group.csv"), index=False)

    order = list(LEVELS)
    for pr in ("A_time", "B_progress"):
        sub = gm[gm.protocol.isin([pr, "none"])]
        print(f"\n===== protocol {pr}: return =====")
        print(sub.pivot(index="group", columns="level", values="ret")[order].round(1)
              .sort_values("train 10-25", ascending=False).to_string())
        print(f"--- success rate ---")
        print(sub.pivot(index="group", columns="level", values="success")[order].round(3).to_string())
        print(f"--- pushes per carry ---")
        print(sub.pivot(index="group", columns="level", values="push_per_carry")[order].round(2).to_string())
        print(f"--- P(drop within 1s | shock) ---")
        print(sub.pivot(index="group", columns="level", values="shock_drop_per_push")[order[1:]].round(3).to_string())


if __name__ == "__main__":
    main()
