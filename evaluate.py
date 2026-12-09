from __future__ import annotations

import argparse
import json
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd

from baseline import low_rule_policy, rule_hl
from claw_env import COND, PHASES, REWARDS, make_env

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")                  # 보고서에 쓴 학습된 모델 (experiments/1207_cuboid/models 의 사본)
EVAL_SEEDS = range(10000, 10300)                       # 최종 평가 300판 (튜닝·학습·모델 선택에 쓰지 않은 시드)
TRAIN_SEEDS = (0, 1, 2)
ALGOS = ("rule", "ppo", "sac", "rppo")
NAMES = {"rule": "Rule", "ppo": "PPO", "sac": "SAC", "rppo": "RPPO", "ppo2M": "PPO"}


# Policy
def model_path(algo, reward="R3", seed=0):
    return os.path.join(MODELS, f"{algo}_{reward}_s{seed}.zip")


def load_low_policy(spec: dict):
    """spec = {"algo": rule|ppo|sac|rppo, "path": model.zip} -> act(obs, env) = [F, v]"""
    algo = spec["algo"]
    if algo == "rule":
        return low_rule_policy()
    if algo == "rppo":                 # LSTM 상태는 판이 바뀌면(env.steps 가 줄어들면) 초기화
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(spec["path"], device="cpu")
        mem = {}

        def act(obs, env):
            k = id(env)
            start = k not in mem or env.steps < mem[k][1]
            a, h = model.predict(obs, state=None if start else mem[k][0], episode_start=np.array([start]), deterministic=True)
            mem[k] = (h, env.steps)
            return a
        return act
    from stable_baselines3 import PPO, SAC
    model = {"sac": SAC, "ppo": PPO, "ppo2M": PPO}[algo].load(spec["path"], device="cpu")
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


def policy_set(algo, reward="R3", seeds=TRAIN_SEEDS, path=None):
    if algo == "rule":
        return "Rule", {0: dict(algo="rule")}
    if path:
        return f"{NAMES[algo]} ({os.path.basename(path)})", {0: dict(algo=algo, path=path)}
    name = f"{NAMES[algo]}-{reward}" + (" 2M" if algo == "ppo2M" else "")
    specs = {s: dict(algo=algo, path=model_path(algo, reward, s)) for s in seeds}
    missing = [v["path"] for v in specs.values() if not os.path.exists(v["path"])]
    if missing:
        print(f"[skip] {name}: 모델 없음 {missing}")
        return name, {}
    return name, specs


def episode(env, hl, seed) -> dict:
    o = env.reset(int(seed))
    n0 = env.low.n_obj
    ret, d = 0.0, False
    while not d:
        o, r, d, ev = env.step(hl(o, env))
        ret += r
    L, e = env.log, env.low
    s = {k: float(sum(x[k] for x in L)) for k in ("succ", "miss", "air", "bounce", "dt")}
    st = e.stats
    s.update(seed=int(seed), ret=ret, n_obj=n0, attempts=len(L), frac=s["succ"] / n0, cleared=float(s["succ"] == n0),
             lost=int(e.lost.sum()), t_end=env.t(), grip_time=st["grip_time"], force_sum=float(st["force_sum"]))
    for k, v in e.phase_times().items():
        s[f"t_{k}"] = v
    if e.occl is not None:
        s["hidden"] = e.n_hidden / max(e.n_frames, 1)
    return s


_POL = {}


def _work(job):
    name, ts, spec, cond, seeds = job
    import torch
    torch.set_num_threads(1)
    k = json.dumps(spec, sort_keys=True)
    if k not in _POL:
        _POL[k] = load_low_policy(spec)
    hl, out = rule_hl(), []
    for s in seeds:
        env = make_env(cond, low_policy=_POL[k])          # 판마다 새 세계 (세계를 재사용하면 같은 시드라도 결과가 달라짐)
        out.append(dict(episode(env, hl, s), policy=name, cond=cond, ts=ts))
        env.close()
    return out


def evaluate(jobs, procs=None, chunk=5) -> pd.DataFrame:
    procs = procs or max(1, min(18, (os.cpu_count() or 2) - 1))
    T = [(n, ts, spec, c, list(seeds)[i:i + chunk]) for n, ts, spec, c, seeds in jobs for i in range(0, len(seeds), chunk)]
    rows = []
    print(f"평가: {sum(len(t[4]) for t in T)}판, 프로세스 {procs}개", flush=True)
    with get_context("fork").Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, T)):
            rows += r
            if (i + 1) % max(1, len(T) // 10) == 0:
                print(f"  {i + 1}/{len(T)}", flush=True)
    return pd.DataFrame(rows)


# 통계
def boot_mean(A, n=4000, seed=0):
    r = np.random.default_rng(seed)
    A = A.values
    out = [A[r.integers(len(A), size=len(A))][:, r.integers(A.shape[1], size=A.shape[1])].mean() for _ in range(n)]
    return np.percentile(out, [2.5, 97.5])


def boot_diff(A, B, n=4000, seed=0):
    r = np.random.default_rng(seed)
    c = A.columns.intersection(B.columns)
    a, b = A[c].values, B[c].values
    out = np.empty(n)
    for i in range(n):
        j = r.integers(len(c), size=len(c))
        out[i] = a[r.integers(len(a), size=len(a))][:, j].mean() - b[r.integers(len(b), size=len(b))][:, j].mean()
    return a.mean() - b.mean(), *np.percentile(out, [2.5, 97.5])


def mat(d, val="succ"):
    return d.pivot_table(index="ts", columns="seed", values=val).sort_index(axis=1)


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pol, cond), g in d.groupby(["policy", "cond"], sort=False):
        att = max(g.attempts.sum(), 1)
        lo, hi = boot_mean(mat(g))
        r = dict(policy=pol, cond=cond, picks=g.succ.mean(), picks_lo=lo, picks_hi=hi, frac=g.frac.mean(), cleared=g.cleared.mean(),
                 miss_rate=g.miss.sum() / att, drop_rate=g.air.sum() / att, miss=g.miss.mean(), drop=g.air.mean(),
                 attempts=g.attempts.mean(), time_per_pick=g.dt.sum() / max(g.succ.sum(), 1),
                 grip_F=g.force_sum.sum() / max(g.grip_time.sum(), 1e-9), ret=g.ret.mean(), seeds=g.ts.nunique(), n=len(g))
        for ph in PHASES:
            r[f"t_{ph}"] = g[f"t_{ph}"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def report(d: pd.DataFrame, ref="Rule"):
    s = summarize(d)
    print("\n=== 결과 (판당 성공 개수와 95% CI, 시도당 집기 실패율·낙하율, 판당 집기 실패·낙하·시도, R3 리턴) ===")
    t = pd.DataFrame({"정책": s.policy, "조건": s.cond, "판당 성공": s.picks.map("{:.2f}".format),
                      "95% CI": [f"{a:.2f} ~ {b:.2f}" for a, b in zip(s.picks_lo, s.picks_hi)],
                      "제거율": s.frac.map("{:.1%}".format), "집기 실패율": s.miss_rate.map("{:.1%}".format),
                      "낙하율": s.drop_rate.map("{:.1%}".format), "집기 실패/판": s["miss"].map("{:.2f}".format),
                      "낙하/판": s["drop"].map("{:.2f}".format), "시도/판": s.attempts.map("{:.1f}".format),
                      "평균 힘[N]": s.grip_F.map("{:.1f}".format), "리턴": s.ret.map("{:.1f}".format),
                      "시드x판": [f"{a}x{n // a}" for a, n in zip(s.seeds, s.n)]})
    print(t.to_string(index=False))
    D = []
    for cond, g in d.groupby("cond", sort=False):
        if ref not in set(g.policy):
            continue
        B = {v: mat(g[g.policy == ref], v) for v in ("succ", "miss", "air")}
        for pol in g.policy.unique():
            if pol == ref:
                continue
            row = dict(조건=cond, 비교=f"{pol} − {ref}")
            for v, lab in (("succ", "판당 성공"), ("miss", "집기 실패/판"), ("air", "낙하/판")):
                m, lo, hi = boot_diff(mat(g[g.policy == pol], v), B[v])
                row[lab] = f"{m:+.2f} ({lo:+.2f} ~ {hi:+.2f})" + (" *" if lo > 0 or hi < 0 else "")
            D.append(row)
    if D:
        print(f"\n=== {ref} 대비 차이 (95% CI, 같은 평가 판끼리 짝지음. * = 0 을 포함하지 않음) ===")
        print(pd.DataFrame(D).to_string(index=False))
    return s


# 실행
EXPS = {
    "exp2": ([("rule", None), ("ppo", "R3"), ("sac", "R3"), ("rppo", "R3")], ["Main"]),
    "exp3": ([("rule", None)] + [("sac", r) for r in REWARDS], ["Main"]),
    "exp4": ([("rule", None), ("ppo", "R3"), ("sac", "R3"), ("sac", "R1")], list(COND)),
    "ppo_long": ([("rule", None), ("ppo", "R3"), ("ppo2M", "R3"), ("sac", "R3")], ["Main"]),
}


def main():
    ap = argparse.ArgumentParser(description="규칙 / PPO / SAC / RPPO 비교 (같은 평가 판)")
    ap.add_argument("--algo", nargs="+", default=["all"], choices=["all", *ALGOS], help="비교할 하위 정책 (all = 넷 다)")
    ap.add_argument("--reward", nargs="+", default=["R3"], choices=list(REWARDS), help="RL 모델의 학습 보상 (여러 개 가능)")
    ap.add_argument("--exp", choices=list(EXPS), help="보고서 실험 재현 (--algo/--reward/--cond 대신)")
    ap.add_argument("--cond", nargs="+", default=["Main"], choices=list(COND), help="평가 조건 (실험 4)")
    ap.add_argument("--model", type=str, default=None, help="모델 파일 하나를 직접 지정 (--algo 는 ppo/sac/rppo 중 하나)")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=list(TRAIN_SEEDS), help="평가할 학습 시드 (models/*_s<시드>.zip)")
    ap.add_argument("--episodes", type=int, default=len(EVAL_SEEDS), help="평가 판 수 (보고서: 300)")
    ap.add_argument("--seed", type=int, default=EVAL_SEEDS[0], help="첫 평가 시드 (보고서: 10000)")
    ap.add_argument("--procs", type=int, default=None, help="병렬 프로세스 수")
    ap.add_argument("--out", type=str, default=None, help="판 단위 결과 CSV 저장 경로")
    args = ap.parse_args()

    if args.exp:
        pairs, conds = EXPS[args.exp]
    else:
        algos = list(ALGOS) if "all" in args.algo else args.algo
        pairs = [(a, None) if a == "rule" else (a, r) for a in algos for r in (["-"] if a == "rule" else args.reward)]
        conds = args.cond
    seeds = range(args.seed, args.seed + args.episodes)
    jobs = []
    for algo, rew in pairs:
        name, specs = policy_set(algo, rew, args.train_seeds, args.model if algo != "rule" else None)
        for c in conds:
            jobs += [(name, ts, spec, c, seeds) for ts, spec in specs.items()]
    if not jobs:
        raise SystemExit("평가할 정책이 없습니다")
    d = evaluate(jobs, args.procs)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        d.to_csv(args.out, index=False)
        print(f"saved -> {args.out}")
    report(d)


if __name__ == "__main__":
    main()
