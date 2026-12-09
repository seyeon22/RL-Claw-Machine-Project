"""실험 5 데이터 수집: 20,000 시도씩 4종류 (온라인 학습과 같은 상호작용 횟수). 학습용 시드 5,000,000~"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from rl import Data  # noqa: E402
from rules import rule  # noqa: E402
from run import episode, get_env  # noqa: E402

N = int(os.environ.get("N_DATA", 20_000))
B = json.load(open(os.path.join(ROOT, "best_rule.json")))       # 튜닝 시드에서 가장 좋은 규칙 (stage2 가 저장)
EXPERT = lambda: rule(B["name"], B.get("w"))  # noqa: E731


def make_policy(kind, seed):
    rng = np.random.default_rng(seed)
    rnd = rule("random", seed=seed)
    if kind == "expert":
        return EXPERT()
    if kind == "random":
        return rnd
    if kind == "noisy":
        ex = EXPERT()
        return lambda o, e=None: rnd(o) if rng.random() < 0.3 else ex(o)
    W = json.load(open(os.path.join(ROOT, "heuristic.json")))["w"]        # mixed: 판마다 규칙 하나
    return [rnd, rule("nearest"), rule("highest"), rule("accessible"), rule("heuristic", W)][int(rng.integers(5))]


def work(a):
    kind, seeds = a
    import torch
    torch.set_num_threads(1)
    env = get_env(dict(level="mixed"))
    return [episode(env, make_policy(kind, s), s, traj=True)[1] for s in seeds]


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    for j, kind in enumerate(("expert", "noisy", "mixed", "random")):
        f = os.path.join(HERE, "data", kind + ".npz")
        if os.path.exists(f):
            continue
        D, ep, s0, rets = Data(N), 0, 5_000_000 + j * 100_000, []
        with get_context("fork").Pool(18) as pool:
            for eps in pool.imap(work, ((kind, range(s0 + i, s0 + i + 10)) for i in range(0, N, 10))):
                for T in eps:
                    if D.n >= N:
                        break
                    rets.append(sum(t[2] for t in T))
                    for o, act, r, o2, d, ev in T:
                        if D.n < N:
                            D.add(o, act, r, o2, d, ev["dt"], ep)
                    ep += 1
                if D.n >= N:
                    pool.terminate()
                    break
        D.save(f)
        print(kind, "시도", D.n, "판", ep, "평균 리턴", np.mean(rets).round(1), flush=True)
