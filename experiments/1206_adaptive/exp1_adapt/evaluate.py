"""실험 1 평가: 상위 선택은 튜닝한 규칙으로 고정하고 운반 정책만 바꿔 13개 조건에서 잰다. 조건마다 300판(10000~10299), RL 은 학습 시드 3개.
   python exp1_adapt/evaluate.py   -> results/summary.csv, diffs.csv, decomp.csv"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ca  # noqa: E402

RES = os.path.join(HERE, "results")
ORDER = ["Fixed 8N (tuned)", "Fixed (DR-tuned)", "Adaptive (DR-tuned)", "Probing rule", "Oracle rule (ref)", "SAC", "Randomized SAC",
         "History SAC", "Probe+History SAC", "SAC-Full (ref)"]
PAIRS = [("History SAC", "Randomized SAC"), ("Probe+History SAC", "Randomized SAC"), ("Probe+History SAC", "History SAC"),
         ("History SAC", "SAC"), ("Probe+History SAC", "SAC"), ("Randomized SAC", "SAC"),
         ("Probe+History SAC", "Fixed 8N (tuned)"), ("Probe+History SAC", "Fixed (DR-tuned)"), ("Probe+History SAC", "Probing rule"),
         ("History SAC", "Fixed (DR-tuned)"), ("Probing rule", "Fixed (DR-tuned)"), ("Probing rule", "Adaptive (DR-tuned)"),
         ("Adaptive (DR-tuned)", "Fixed (DR-tuned)"), ("Fixed (DR-tuned)", "Fixed 8N (tuned)"),
         ("SAC-Full (ref)", "Randomized SAC"), ("SAC-Full (ref)", "Probe+History SAC"), ("Probe+History SAC", "Oracle rule (ref)")]
COMP = {"성공 +20": lambda g: 20 * g.succ, "들어올림 +2": lambda g: 2 * g.lift, "낙하 -10": lambda g: -10 * g["drop"],
        "힘 비용": lambda g: -g.force, "시간": lambda g: -g.dt}

if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    d = ca.run(ca.jobs(ORDER, list(ca.COND)))
    s = ca.C.summarize(d, ("policy", "cond"))
    s.to_csv(os.path.join(RES, "summary.csv"), index=False)
    pd.set_option("display.width", 300)
    for v in ("ret", "succ_rate", "drop_rate", "grip_F", "picks", "time_per_succ"):
        t = s.pivot_table(index="policy", columns="cond", values=v)
        print(f"\n== {v}\n" + t.reindex([o for o in ORDER if o in t.index])[[c for c in ca.COND if c in t.columns]].round(3 if "rate" in v else 1).to_string())
    D = ca.diffs(d, PAIRS, list(ca.COND), ("ret", "ret_noforce", "succ", "dt"))
    D.to_csv(os.path.join(RES, "diffs.csv"), index=False)
    print("\n== 차이 (95% CI)\n" + D[D.val == "ret"].round(1).to_string())
    R = []
    base = "Randomized SAC"
    for c in ca.COND:
        h = d[(d.policy == base) & (d.cond == c)]
        for pol in ORDER:
            g = d[(d.policy == pol) & (d.cond == c)]
            if len(g) and len(h) and pol != base:
                R.append(dict(cond=c, policy=pol, **{k: f(g).mean() - f(h).mean() for k, f in COMP.items()}, total=g.ret.mean() - h.ret.mean()))
    pd.DataFrame(R).to_csv(os.path.join(RES, "decomp.csv"), index=False)
