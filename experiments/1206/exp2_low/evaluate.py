"""실험 2 평가: 상위 선택은 Optimized heuristic 으로 고정하고 하위 운반 정책만 바꿔 8개 환경에서 잰다.
평가 배치 10000~10299 (앞 100판은 1204 최종 평가 배치와 같음). SAC 는 학습 시드 3개(0~2) 모두 쓴다.
   python evaluate.py        -> results/episodes.jsonl, summary.csv, diffs.csv, decomp.csv"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cond import COND, LOW_RULE, C, cfg, chosen, fixed, sac  # noqa: E402

SEEDS = range(10000, 10300)
RES = os.path.join(HERE, "results")
TUNED = "Rule 8N (tuned)"
ORDER = ["Rule 6N", TUNED, "Rule 10N", "Adaptive rule", "Oracle rule", "SAC", "Randomized SAC"]


def jobs():
    A, O = chosen("adaptive.json"), chosen("oracle_rule.json")
    J = []
    for c in COND:
        pol = {"Rule 6N": {0: fixed(6)}, TUNED: {0: LOW_RULE}, "Rule 10N": {0: fixed(10)},
               "SAC": {s: sac(p) for s, p in C.LOW_SAC.items()}}
        if A:
            pol["Adaptive rule"] = {0: A["spec"]}
        if O:
            pol["Oracle rule"] = {0: O[c]["spec"]}
        dr = sorted(glob.glob(os.path.join(HERE, "models", "dr_sac_s?.zip")))
        if dr:
            pol["Randomized SAC"] = {int(p[-5]): sac(p) for p in dr}
        for n, ss in pol.items():
            J += [(f"{n}|{c}@{s}", C.HEUR, cfg(c, low), SEEDS) for s, low in ss.items()]
    return J


COMP = {"성공 +20": lambda g: 20 * g.succ, "들어올림 +2": lambda g: 2 * g.lift, "낙하 -10": lambda g: -10 * g["drop"],
        "힘 비용": lambda g: -g.force, "시간": lambda g: -g.dt}


if __name__ == "__main__":
    d = C.split(C.evaluate(jobs(), cache=os.path.join(RES, "episodes.jsonl"), chunk=10))
    d[["policy", "cond"]] = d.name.str.split("|", expand=True)
    d["ret_noforce"] = d.ret + d.force
    s = C.summarize(d, ("policy", "cond"))
    s.to_csv(os.path.join(RES, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    for v in ("ret", "succ_rate", "drop_rate", "force", "grip_F", "picks", "time_per_succ"):
        t = s.pivot_table(index="policy", columns="cond", values=v)
        print(f"\n== {v}\n" + t.reindex([o for o in ORDER if o in t.index])[list(COND)].round(3 if "rate" in v else 1).to_string())
    # 짝지은 차이 (같은 평가 배치), 95% CI
    pairs = [("SAC", TUNED), ("SAC", "Oracle rule"), ("SAC", "Adaptive rule"), ("Adaptive rule", TUNED), ("Randomized SAC", "SAC"),
             ("Randomized SAC", TUNED), ("Rule 10N", TUNED), ("Oracle rule", TUNED)]
    R = []
    for c in COND:
        for a, b in pairs:
            for val in ("ret", "ret_noforce"):
                A, B = C.mat(d, f"{a}|{c}", val), C.mat(d, f"{b}|{c}", val)
                if len(A) and len(B):
                    R.append((c, a, b, val, *C.boot_diff(A, B)))
    D = pd.DataFrame(R, columns="cond A B val ret_A ret_B diff lo hi".split())
    D["sig"] = np.where((D.lo > 0) | (D.hi < 0), "O", "")
    D.to_csv(os.path.join(RES, "diffs.csv"), index=False)
    print("\n== 차이 (95% CI)\n" + D[D.val == "ret"].round(1).to_string())
    # 리턴을 성분별로 나눈 차이: SAC - 규칙
    R = []
    for c in COND:
        for pol in [o for o in ORDER if o != TUNED]:
            g, h = d[(d.policy == pol) & (d.cond == c)], d[(d.policy == TUNED) & (d.cond == c)]
            if len(g):
                R.append(dict(cond=c, policy=pol, **{k: f(g).mean() - f(h).mean() for k, f in COMP.items()}, total=g.ret.mean() - h.ret.mean()))
    P = pd.DataFrame(R)
    P.to_csv(os.path.join(RES, "decomp.csv"), index=False)
    print("\n== 리턴 차이의 성분 (정책 - Rule 8N)\n" + P.round(1).to_string())
