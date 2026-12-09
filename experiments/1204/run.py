"""평가 공용: (이름, 정책 스펙, 환경 설정) x 시드 를 병렬로 돌려 에피소드 표를 만든다. 끝난 (label, seed) 는 캐시에서 건너뛴다."""
import json
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd

from tasks import make_env

_E = {}


def get_env(cfg):
    k = json.dumps(cfg, sort_keys=True, default=list)
    if k not in _E:
        for old in _E.values():
            old.close()
        _E.clear()
        _E[k] = make_env(**{a: (tuple(b) if a == "n_objects" else b) for a, b in cfg.items()})
    return _E[k]


_P = {}


def get_policy(spec):
    from rules import lookahead, rule
    k = json.dumps(spec, sort_keys=True)
    if k not in _P or spec["kind"] == "rule":
        if spec["kind"] == "rule":
            _P[k] = rule(spec["name"], spec.get("w"), spec.get("seed", 0))
        elif spec["kind"] == "lookahead":
            _P[k] = lookahead(get_policy(spec["base"]), spec.get("depth", 3), spec.get("samples", 2), spec.get("gamma", 1.0))
        else:
            from rl import load_policy
            _P[k] = load_policy(spec)
    return _P[k]


def episode(env, pol, seed, first=None, traj=False):
    o = env.reset(int(seed))
    T, ret, d = [], 0.0, False
    n0 = int(o["mask"].sum())
    acc = []
    while not d:
        acc.append(int(((o["obj"][:, 9] < 0.3) & o["mask"]).sum()))       # 접근하기 쉬운 물체 수
        a = first if (first is not None and not T) else pol(o, env)
        o2, r, d, ev = env.step(a)
        T.append((o, a, r, o2, d, ev))
        ret += r
        o = o2
    L = env.log
    s = {k: float(sum(e[k] for e in L)) for k in ("succ", "lift", "drop", "miss", "air", "force", "dt")}
    s.update(seed=int(seed), ret=ret, n_obj=n0, attempts=len(L), frac=s["succ"] / n0, acc=float(np.mean(acc)),
             order=" ".join(str(e["k"]) for e in L), z=" ".join(f"{e['z']:.3f}" for e in L), ok=" ".join(str(e["succ"]) for e in L))
    return (s, T) if traj else s


def _work(a):
    label, spec, cfg, seeds = a
    import torch
    torch.set_num_threads(1)
    env, pol = get_env(cfg), get_policy(spec)
    return [dict(episode(env, pol, s), label=label) for s in seeds]


def evaluate(jobs, cache=None, procs=None, chunk=10):
    """jobs: [(label, spec, env cfg, seeds)]"""
    procs = procs or int(os.environ.get("NPROC", 18))
    old = pd.read_json(cache, lines=True) if cache and os.path.exists(cache) and os.path.getsize(cache) else pd.DataFrame()
    done = set(zip(old.label, old.seed)) if len(old) else set()
    tasks = []
    for lab, spec, cfg, seeds in jobs:
        s = [int(x) for x in seeds if (lab, int(x)) not in done]
        tasks += [(lab, spec, cfg, s[i:i + chunk]) for i in range(0, len(s), chunk)]
    rows = []
    if tasks:
        with get_context("fork").Pool(procs) as pool:
            for r in pool.imap_unordered(_work, tasks):
                rows += r
                if cache:
                    with open(cache, "a") as f:
                        f.write("".join(json.dumps(x) + "\n" for x in r))
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    return df[df.label.isin({j[0] for j in jobs})].reset_index(drop=True)


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])
