"""실험 1: 난이도(easy/medium/hard/mixed)별 물체 선택 규칙 비교 + 첫 선택만 바꿔 보기.  평가 시드 10000~"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from run import boot, evaluate, get_env, get_policy  # noqa: E402

RES = os.path.join(HERE, "results")
W = json.load(open(os.path.join(os.path.dirname(HERE), "heuristic.json")))["w"]
HEUR = dict(kind="rule", name="heuristic", w=W)
POL = {"Random": dict(kind="rule", name="random"), "Nearest": dict(kind="rule", name="nearest"),
       "Highest": dict(kind="rule", name="highest"), "Accessible": dict(kind="rule", name="accessible"), "Optimized heuristic": HEUR,
       "Lookahead 1": dict(kind="lookahead", base=HEUR, depth=1, samples=3),
       "Lookahead 3": dict(kind="lookahead", base=HEUR, depth=3, samples=3)}
LEV = ("easy", "medium", "hard", "mixed")


def first_choice(a):
    """배치 하나에서 첫 선택만 후보별로 바꾸고 이후는 Optimized heuristic. 잡음 표본 R 개씩."""
    level, seed, R = a
    import torch
    torch.set_num_threads(1)
    env, pol = get_env(dict(level=level)), get_policy(HEUR)
    o0 = env.reset(seed)
    st = env.save()
    h = pol(o0, env)
    rows = []
    for k in np.flatnonzero(o0["mask"]):
        for s in range(R):
            env.restore(st, noise_seed=77_000 + seed * 100 + s)
            o, r, d, ev = env.step(int(k))
            tot, r1 = r, r
            while not d:
                o, r, d, _ = env.step(pol(o, env))
                tot += r
            rows.append(dict(level=level, seed=seed, k=int(k), s=s, ret=tot, r1=r1, heur=int(k == h)))
    env.free(st)
    return rows


if __name__ == "__main__":
    jobs = []
    for lev in LEV:
        for n, p in POL.items():
            jobs.append((f"{lev}|{n}", p, dict(level=lev), range(10000, 10100)))
    d = evaluate(jobs, cache=os.path.join(RES, "episodes.jsonl"), chunk=5)
    d[["level", "policy"]] = d.label.str.split("|", expand=True)
    rows = []
    for (lev, pol), g in d.groupby(["level", "policy"]):
        lo, hi = boot(g.ret)
        rows.append(dict(level=lev, policy=pol, ret=g.ret.mean(), sd=g.ret.std(), lo=lo, hi=hi, succ=g.succ.mean(), frac=g.frac.mean(),
                         miss_rate=g.miss.sum() / g.attempts.sum(), drops=g["drop"].mean(), attempts=g.attempts.mean(), n=len(g)))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(s.pivot_table(index="policy", columns="level", values="ret").loc[list(POL), list(LEV)].round(1).to_string())
    f = os.path.join(RES, "first_choice.csv")
    if not os.path.exists(f):
        with get_context("fork").Pool(18) as pool:
            rr = pool.map(first_choice, [(lev, 10000 + i, 8) for lev in LEV for i in range(30)], chunksize=1)
        pd.DataFrame(sum(rr, [])).to_csv(f, index=False)
    c = pd.read_csv(f)
    # 표본 절반(A)에서 가장 좋은/나쁜 첫 선택을 고르고 나머지 절반(B)에서 잰다 (우연히 높은 값을 고르는 편향 제거)
    out = []
    for (lev, seed), g in c.groupby(["level", "seed"]):
        A, B = g[g.s < 4].groupby("k").ret.mean(), g[g.s >= 4].groupby("k").ret.mean()
        out.append(dict(level=lev, seed=seed, best=B[A.idxmax()], worst=B[A.idxmin()], avg=B.mean(), heur=g[(g.heur == 1) & (g.s >= 4)].ret.mean()))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(RES, "first_choice_summary.csv"), index=False)
    print(out.groupby("level")[["best", "heur", "avg", "worst"]].mean().round(1))
