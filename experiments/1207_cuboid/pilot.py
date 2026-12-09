"""예비 실험: 직육면체 물리 검증과 집기 위치(3x3 후보)에 따른 성공률 차이.   python pilot.py  -> results/pilot_*.csv

(a) single : 통에 직육면체 1개만 떨어뜨리고, 9개 후보를 모두 같은 장면(같은 시드 = 같은 물체·조준 오차)에서 시도
             힘 4/6/8/10N (운반 속도는 기본 규칙) -> 물리 검증 (힘·질량·마찰에 따라 성공률이 그럴듯하게 변하나)
(b) pile   : 실제 적재 더미(6~10개)의 첫 결정에서, 보이는 물체 전부 x 후보 9개를 같은 장면에서 시도 (10N 규칙 운반)
             -> 같은 물체에서 후보만 바꿨을 때 성공률이 얼마나 달라지나, 관측한 막힘 특징이 결과를 설명하나
시드: 튜닝 시드 200~ (최종 평가 배치와 겹치지 않음)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb  # noqa: E402


def one(seed, i, j, F, level=None, n_objects=(6, 10)):
    env = cb.make_env(level=level, n_objects=n_objects)
    env.low_pol = cb.build_low(cb.fixed(F))
    o = env.reset(seed)
    idx = np.flatnonzero(o["mask"].any(1))
    if i >= len(idx):
        env.close()
        return None
    k = int(idx[i])
    feat = dict(valid=bool(o["mask"][k, j]), block=float(o["cand"][k, j, 8]), blk_max=float(o["cand"][k, j, 4:8].max()),
                block_c=float(o["cand"][k, cb.CENTER, 8]), n_valid=int(o["mask"][k].sum()), z=float(o["obj"][k, 2]),
                flat=float(o["obj"][k, 10]), cov=float(o["obj"][k, 13]), above=float(o["obj"][k, 12]),
                u=float(o["cand"][k, j, 2]), v=float(o["cand"][k, j, 3]))
    ob = env.low.objects[k]
    _, r, _, ev = env.step(k * cb.NC + j)
    out = dict(seed=seed, obj=i, k=k, j=j, F=F, n_vis=len(idx), succ=ev["succ"], miss=ev["miss"], air=ev["air"], dt=ev["dt"],
               m=ob.mass, mu=ob.friction, L=ob.dims[0], W=ob.dims[1], H=ob.dims[2], **feat)
    env.close()
    return out


def _work(args):
    return [r for r in (one(*a) for a in args) if r is not None]


def run(tasks, path, procs=18, chunk=20):
    from multiprocessing import get_context
    if os.path.exists(path):
        return pd.read_csv(path)
    T = [tasks[i:i + chunk] for i in range(0, len(tasks), chunk)]
    rows = []
    with get_context("fork").Pool(procs) as pool:
        for k, R in enumerate(pool.imap_unordered(_work, T)):
            rows += R
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(T)}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(path, index=False)
    return d


if __name__ == "__main__":
    os.makedirs(cb.RES, exist_ok=True)
    pd.set_option("display.width", 200)
    procs = int(os.environ.get("NPROC", 18))
    # (a) 한 개
    T = [(s, 0, j, F, None, (1, 1)) for s in range(200, 500) for j in range(cb.NC) for F in (4.0, 6.0, 8.0, 10.0)]
    a = run(T, os.path.join(cb.RES, "pilot_single.csv"), procs)
    a["fail"] = 1 - a.succ
    print("== (a) 한 개, 유효 후보만: 힘별 결과")
    print(a[a.valid].groupby("F")[["succ", "miss", "air"]].mean().round(3).to_string())
    a["hard"] = pd.qcut(a.m / a.mu, 3, labels=["easy", "mid", "hard"])
    print(a[a.valid].pivot_table(index="F", columns="hard", values="succ", observed=True).round(3).to_string())
    print("\n== (a) 10N: 가운데 vs 가장자리 후보 (유효 후보만)")
    a10 = a[(a.F == 10) & a.valid].copy()
    a10["pos"] = np.where(a10.j == cb.CENTER, "center", np.where(cb.OFFS[a10.j].__abs__().sum(1) == 1, "edge", "corner"))
    print(a10.groupby("pos")[["succ", "miss", "air"]].agg(["mean", "count"]).round(3).to_string())
    print("무효 후보 (윗면 밖) 10N:", a[(a.F == 10) & ~a.valid][["succ", "miss", "air"]].mean().round(3).to_dict())

    # (b) 더미
    T = [(s, i, j, 10.0) for s in range(200, 500) for i in range(12) for j in range(cb.NC)]
    b = run(T, os.path.join(cb.RES, "pilot_pile.csv"), procs)
    print("\n== (b) 더미 첫 결정: 후보 위치별 (유효 후보만)")
    bv = b[b.valid].copy()
    bv["pos"] = np.where(bv.j == cb.CENTER, "center", np.where(np.abs(cb.OFFS[bv.j]).sum(1) == 1, "edge", "corner"))
    print(bv.groupby("pos")[["succ", "miss", "air", "dt"]].mean().round(3).to_string())
    g = bv.groupby(["seed", "obj"])
    best = g.succ.max()
    cen = bv[bv.j == cb.CENTER].set_index(["seed", "obj"]).succ
    print(f"물체마다: 가운데 성공률 {cen.mean():.3f}, 유효 후보 평균 {g.succ.mean().mean():.3f}, 가장 좋은 후보(사후) {best.mean():.3f}")
    print(f"가운데가 실패한 물체 중 다른 후보로 성공한 비율 {(best[cen.index][cen == 0] > 0).mean():.3f}")
    bv["bq"] = pd.cut(bv.block, [-0.01, 0.01, 0.5, 1.5, 100], labels=["0", "0~0.5", "0.5~1.5", ">1.5"])
    print("\n관측 막힘(후보 발 4개 합) 구간별:")
    print(bv.groupby("bq", observed=True)[["succ", "miss", "air"]].agg(["mean", "count"]).round(3).to_string())
    print("무효 후보:", b[~b.valid][["succ", "miss", "air"]].mean().round(3).to_dict())
