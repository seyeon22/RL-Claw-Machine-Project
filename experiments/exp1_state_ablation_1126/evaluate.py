"""
1순위 실험: SAC-Full vs SAC-Phase (+ SAC 속도 패턴 모방 규칙, 부드러운 가감속 규칙)
=====================================================================================
질문: SAC 가 규칙보다 높은 이유가 '물체 상태를 보고 적응' 해서인가, '좋은 속도 패턴' 을 찾아서인가?

단계
 1) 튜닝 시드(200~229) 에서 SAC-Full 각 시드의 롤아웃을 기록
    -> (단계, 단계 경과 시간 0.1s 칸)별 평균 속도표 = 'SAC 모방 규칙' (물체 정보 없이 SAC 의 평균 속도 패턴만 재생)
    -> 운반 단계별 물체 관측 평균 (개입 실험용)
 2) 튜닝 시드(200~249) 에서 속도 변화량 제한(부드러운 가감속) 격자 탐색: 모방 규칙, 기존 단계별 규칙 각각
 3) 최종 평가 시드(10000~10099, 100판) 에서 모든 정책 비교
 4) 분석: SAC 행동을 (단계, 시간) 만으로 얼마나 설명하는지 vs 물체 상태를 더하면 얼마나 더 설명되는지 (R^2)

    python experiments/exp1_state_ablation_1126/evaluate.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from common.runner import (BASE_TASK, EVAL_EPISODES, EVAL_SEED, TUNE_SEED, evaluate, model_env_kwargs,  # noqa: E402
                           paired_diff, summarize)
from common.policies import REACTIVE_TUNED, SCHEDULE_TUNED  # noqa: E402

NPROC = int(os.environ.get("NPROC", 4))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
MODELS = os.path.join(HERE, "models")
SEEDS = (0, 1, 2)
BIN = 0.1
CARRY = ("CLOSE", "LIFT", "TRANSPORT", "LOWER")


def mpath(kind, s):
    return os.path.join(MODELS, f"{kind}_s{s}.zip")


def build_table(traj: pd.DataFrame, min_n=5) -> dict:
    """(단계, 단계 경과시간 칸) 별 평균 속도. 표본이 적은 칸은 이전 칸 값을 이어 쓴다."""
    traj = traj[traj.phase != "NONE"].copy()
    traj["bin"] = (traj.phase_t / BIN).astype(int)
    table = {}
    for ph, g in traj.groupby("phase"):
        stats = g.groupby("bin")["speed"].agg(["mean", "size"])
        nb = int(stats.index.max()) + 1
        arr, last = [], float(g.speed.mean())
        for b in range(nb):
            if b in stats.index and stats.loc[b, "size"] >= min_n:
                last = float(stats.loc[b, "mean"])
            arr.append(last)
        table[ph] = arr
    return table


def main():
    task = dict(BASE_TASK)
    tune30 = range(TUNE_SEED, TUNE_SEED + 30)
    tune50 = range(TUNE_SEED, TUNE_SEED + 50)
    evals = range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)
    full = {s: mpath("full", s) for s in SEEDS if os.path.exists(mpath("full", s))}
    phase = {s: mpath("phase", s) for s in SEEDS if os.path.exists(mpath("phase", s))}
    print("models:", list(full), list(phase))

    # ---------------- 1) SAC-Full 롤아웃 -> 모방 속도표 ----------------
    tab_path = os.path.join(OUT, "mimic_tables.json")
    if not os.path.exists(tab_path):
        jobs = [(f"full_s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), tune30) for s, p in full.items()]
        _, traj = evaluate(jobs, NPROC, record="obs", cache=os.path.join(OUT, "cache_tune"))
        traj.to_csv(os.path.join(OUT, "tune_traj_full.csv.gz"), index=False)
        tables = {lab: build_table(g) for lab, g in traj.groupby("label")}
        json.dump(tables, open(tab_path, "w"))
    tables = json.load(open(tab_path))

    # ---------------- 2) 부드러운 가감속 격자 탐색 (튜닝 시드) ----------------
    grid_path = os.path.join(OUT, "smooth_grid_tune.csv")
    steps = [0.05, 0.1, 0.2, 1.0]          # m/s per 0.1s 제어 스텝 (1.0 = 사실상 제한 없음)
    if not os.path.exists(grid_path):
        jobs = []
        bases = {"schedule": SCHEDULE_TUNED}
        bases.update({f"mimic_{k}": {"kind": "table", "table": t, "bin_dt": BIN} for k, t in tables.items()})
        for bname, bspec in bases.items():
            for up in steps:
                for down in steps:
                    spec = bspec if (up == 1.0 and down == 1.0) else {"kind": "rate", "base": bspec, "up": up, "down": down}
                    jobs.append((f"{bname}|up={up}|down={down}", spec, task, tune50))
        df, _ = evaluate(jobs, NPROC, cache=os.path.join(OUT, "cache_grid"))
        s = summarize(df).reset_index()
        s[["base", "up", "down"]] = s["label"].str.split("|", expand=True)
        s.to_csv(grid_path, index=False)
    grid = pd.read_csv(grid_path)
    best = {}
    for b, g in grid.groupby("base"):
        r = g.sort_values("return", ascending=False).iloc[0]
        best[b] = (float(r["up"].split("=")[1]), float(r["down"].split("=")[1]), float(r["return"]))
    print("best smoothing (tuning seeds):", best)

    # ---------------- 3) 최종 평가 (평가 시드 100판) ----------------
    ev_path = os.path.join(OUT, "eval_episodes.csv")
    if not os.path.exists(ev_path):
        jobs = []
        for s, p in full.items():
            jobs.append((f"SAC-Full s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        for s, p in phase.items():
            jobs.append((f"SAC-Phase s{s}", {"kind": "sac", "path": p}, model_env_kwargs(p), evals))
        for k, t in tables.items():
            s = k.split("_s")[1]
            tspec = {"kind": "table", "table": t, "bin_dt": BIN}
            jobs.append((f"Mimic(SAC-Full s{s}) raw", tspec, task, evals))
            up, down, _ = best[f"mimic_{k}"]
            jobs.append((f"Mimic(SAC-Full s{s}) smooth", {"kind": "rate", "base": tspec, "up": up, "down": down},
                         task, evals))
        up, down, _ = best["schedule"]
        jobs += [
            ("Schedule rule (tuned)", SCHEDULE_TUNED, task, evals),
            ("Schedule rule + smooth", {"kind": "rate", "base": SCHEDULE_TUNED, "up": up, "down": down}, task, evals),
            ("Reactive rule (tuned)", REACTIVE_TUNED, task, evals),
            ("Empty 1.0 / carry 0.2", {"kind": "phase_rule", "v_empty": 1.0, "v_carry": 0.2}, task, evals),
            ("Fixed v=0.2", {"kind": "fixed", "v": 0.2}, task, evals),
            ("Oracle rule *", {"kind": "oracle"}, task, evals),
        ]
        old = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "sac_push.zip")
        if os.path.exists(old):
            jobs.append(("(ref) old sac_push", {"kind": "sac", "path": old},
                         dict(model_env_kwargs(old), num_objects=(6, 10)), evals))
        df, traj = evaluate(jobs, NPROC, record=True, cache=os.path.join(OUT, "cache_eval"))
        df.to_csv(ev_path, index=False)
        traj.to_csv(os.path.join(OUT, "eval_traj.csv.gz"), index=False)
    df = pd.read_csv(ev_path)
    summ = summarize(df)
    summ.to_csv(os.path.join(OUT, "eval_summary.csv"))
    print(summ[["return", "return_se", "success", "drops", "time", "pushes", "carries"]].round(2).to_string())

    # 그룹(시드 평균) 표
    def grp(label):
        for k in ("SAC-Full", "SAC-Phase", "Mimic(SAC-Full", ):
            if label.startswith(k):
                return k.replace("(SAC-Full", "") + (" raw" if label.endswith("raw") else " smooth" if label.endswith("smooth") else "")
        return label
    df["group"] = df.label.map(grp)
    seedlevel = df.groupby(["group", "label"])["ret"].mean().reset_index()
    g = seedlevel.groupby("group")["ret"].agg(["mean", "std", "size"]).rename(columns={"size": "n_seeds"})
    g2 = df.groupby("group")[["success_rate", "drops", "sim_time", "pushes", "carries"]].mean()
    gt = g.join(g2).sort_values("mean", ascending=False)
    gt.to_csv(os.path.join(OUT, "eval_group_summary.csv"))
    print("\n[seed-averaged]\n" + gt.round(2).to_string())

    # paired 비교 (같은 평가 시드)
    rows = []
    def pairs():
        for s in SEEDS:
            yield f"SAC-Full s{s}", f"SAC-Phase s{s}"
            yield f"SAC-Full s{s}", f"Mimic(SAC-Full s{s}) raw"
            yield f"SAC-Full s{s}", f"Mimic(SAC-Full s{s}) smooth"
            yield f"SAC-Full s{s}", "Schedule rule (tuned)"
            yield f"SAC-Phase s{s}", "Schedule rule (tuned)"
        yield "Schedule rule + smooth", "Schedule rule (tuned)"
    for a, b in pairs():
        if a in set(df.label) and b in set(df.label):
            m, lo, hi, n = paired_diff(df, a, b)
            rows.append(dict(a=a, b=b, diff=m, ci_lo=lo, ci_hi=hi, n=n))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(os.path.join(OUT, "paired_diffs.csv"), index=False)
    print("\n[paired differences, 95% CI]\n" + pdf.round(2).to_string())


if __name__ == "__main__":
    main()
