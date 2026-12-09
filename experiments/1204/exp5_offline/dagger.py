"""선택 실험 (DAgger): 시뮬레이터로 한 수 앞을 보는 Lookahead 를 선생님으로 삼아 빠른 정책을 학습한다.
1회차는 규칙이 방문한 상태, 2~3회차는 학습 중인 정책이 방문한 상태에 선생님이 정답을 단다.  python dagger.py <시드>
BC(1회차만)와 DAgger(3회차) 를 같은 라벨 개수로 비교한다."""
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from collect import EXPERT  # noqa: E402
from rl import Data, load_policy, offline  # noqa: E402
from rules import lookahead  # noqa: E402
from run import get_env  # noqa: E402

M = os.path.join(HERE, "models")
PER = 2000       # 회차당 라벨 수


def work(a):
    src, seeds = a
    torch.set_num_threads(1)
    env = get_env(dict(level="mixed"))
    beh = EXPERT() if src == "rule" else load_policy(dict(path=src))
    teach = lookahead(EXPERT(), depth=1, samples=4)
    out = []
    for s in seeds:
        o, d = env.reset(s), False
        while not d:
            lab = teach(o, env)
            out.append((o, lab))
            o, _, d, _ = env.step(beh(o, env))
    return out


def label(src, s0, n):
    D = []
    with get_context("fork").Pool(18) as pool:
        for x in pool.imap_unordered(work, ((src, range(s0 + i, s0 + i + 3)) for i in range(0, n, 3))):
            D += x
            if len(D) >= n:
                pool.terminate()
                break
    return D[:n]


def fit(L, seed, out):
    D = Data(len(L))
    for o, a in L:
        D.add(o, a, 0.0, o, True)
    torch.save(offline("bc", D, seed, updates=6000).state_dict(), out)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    final = os.path.join(M, f"teacher_dagger_s{seed}.pt")
    if os.path.exists(final):
        sys.exit(0)
    s0 = 8_000_000 + 100_000 * seed
    L = label("rule", s0, PER)
    tmp = fit(L, seed, os.path.join(M, f"dagger_tmp_s{seed}.pt"))
    fit(L + label("rule", s0 + 10_000, 2 * PER), seed, os.path.join(M, f"teacher_bc_s{seed}.pt"))
    for it in (1, 2):
        L += label(tmp, s0 + 20_000 * (it + 1), PER)
        tmp = fit(L, seed, tmp)
    os.replace(tmp, final)
    print("done", seed)
