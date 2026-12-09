"""실험 1 평가: 관측만 다른 상위 A2C 4종 + 참고 정책 (mixed, 평가 배치 10000~10099, 학습 시드마다 100판)
   python evaluate.py   -> results/episodes.jsonl, summary.csv, diffs.csv, curve.csv"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import c1206 as C  # noqa: E402

RES = os.path.join(HERE, "results")
MIX = dict(level="mixed")
ORDER = ["Optimized heuristic", "A2C-Partial", "A2C-Clean", "A2C-Geometry", "A2C-Full", "BC-Partial (teacher)", "BC-Full (teacher)",
         "Lookahead 1", "Lookahead 3"]


def models(mode, final=True):
    if mode == "partial":
        pat = os.path.join(C.B4, "models", "a2c_n1_s?" + (".pt" if final else "_*.pt"))
    else:
        pat = os.path.join(HERE, "models", f"a2c_{mode}_s?" + (".pt" if final else "_*.pt"))
    return sorted(glob.glob(pat))


def jobs():
    J = [("Optimized heuristic@0", C.HEUR, dict(MIX, obs="partial"), C.SEEDS),
         ("Lookahead 1@0", dict(kind="lookahead", base=C.HEUR, depth=1, samples=4), MIX, C.SEEDS),
         ("Lookahead 3@0", dict(kind="lookahead", base=C.HEUR, depth=3, samples=3), MIX, C.SEEDS)]
    for m in ("partial", "clean", "geometry", "full"):
        for p in models(m):
            s = re.search(r"_s(\d)\.pt", p).group(1)
            J.append((f"A2C-{m.capitalize()}@{s}", dict(kind="netx", path=p), dict(MIX, obs=m), C.SEEDS))
    for m in ("partial", "full"):
        for p in sorted(glob.glob(os.path.join(HERE, "models", f"bc_{m}_s?.pt"))):
            s = re.search(r"_s(\d)\.pt", p).group(1)
            J.append((f"BC-{m.capitalize()} (teacher)@{s}", dict(kind="netx", path=p), dict(MIX, obs=m), C.SEEDS))
    return J


def curve():
    """학습 곡선: 체크포인트를 검증 시드 300~349 에서"""
    J = []
    for m in ("partial", "clean", "geometry", "full"):
        for p in models(m, final=False):
            s, t = re.search(r"_s(\d)_(\d+)\.pt", p).groups()
            if int(t) in (5000, 10000, 15000):
                J.append((f"{m}|{t}@{s}", dict(kind="netx", path=p), dict(MIX, obs=m), range(300, 350)))
        for p in models(m):
            s = re.search(r"_s(\d)\.pt", p).group(1)
            J.append((f"{m}|20000@{s}", dict(kind="netx", path=p), dict(MIX, obs=m), range(300, 350)))
    d = C.split(C.evaluate(J, cache=os.path.join(RES, "curve.jsonl")))
    d[["mode", "t"]] = d.name.str.split("|", expand=True)
    s = C.summarize(d, ("mode", "t"))
    s.to_csv(os.path.join(RES, "curve.csv"), index=False)
    print(s.pivot_table(index="t", columns="mode", values="ret").round(1).to_string())


if __name__ == "__main__":
    d = C.split(C.evaluate(jobs(), cache=os.path.join(RES, "episodes.jsonl"), chunk=5))
    s = C.summarize(d)
    s["order"] = s.name.map({n: i for i, n in enumerate(ORDER)})
    s = s.sort_values("order").drop(columns="order")
    s.to_csv(os.path.join(RES, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s[["name", "ret", "lo", "hi", "seed_sd", "picks", "succ_rate", "miss_rate", "drop_rate", "attempts", "seeds", "n"]].round(2).to_string())
    H = "Optimized heuristic"
    pairs = [(f"A2C-{m}", "A2C-Partial") for m in ("Clean", "Geometry", "Full")] + [(f"A2C-{m}", H) for m in ("Partial", "Clean", "Geometry", "Full")] \
        + [("Lookahead 1", "A2C-Full"), ("Lookahead 1", H), ("Lookahead 3", H), ("BC-Full (teacher)", "BC-Partial (teacher)"),
           ("BC-Full (teacher)", "A2C-Full"), ("BC-Partial (teacher)", H), ("BC-Full (teacher)", H), ("Lookahead 1", "BC-Full (teacher)")]
    R = []
    for a, b in pairs:
        A, B = C.mat(d, a), C.mat(d, b)
        if len(A) and len(B):
            R.append((a, b, *C.boot_diff(A, B)))
    D = pd.DataFrame(R, columns="A B ret_A ret_B diff lo hi".split())
    D["sig"] = np.where((D.lo > 0) | (D.hi < 0), "O", "")
    D.to_csv(os.path.join(RES, "diffs.csv"), index=False)
    print("\n== 차이 (95% CI)\n" + D.round(1).to_string())
    curve()
