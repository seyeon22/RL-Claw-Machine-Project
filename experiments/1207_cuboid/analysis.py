"""최종 평가 결과 정리.   python analysis.py  -> results/summary.csv, results/diffs.csv
95% CI: 학습 시드와 평가 판을 함께 다시 뽑은 bootstrap. 차이는 같은 평가 판끼리 짝지었다."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb  # noqa: E402

EVAL = os.path.join(cb.RES, "episodes.jsonl")
VALS = ("succ", "miss", "air", "attempts", "frac", "cleared")

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = cb.load(pd.read_json(EVAL, lines=True).drop_duplicates(["label", "seed"]))
    d = d[d.seed.isin(list(cb.SEEDS))]
    s = cb.summarize(d)
    s.to_csv(os.path.join(cb.RES, "summary.csv"), index=False)
    pol = set(d.policy)
    low = cb.js(os.path.join(cb.RES, "low_choice.json")) or {}
    n = {"ppo": "PPO", "sac": "SAC"}.get(low.get("algo"), "PPO")
    P = []
    # 실험 1
    for a, b in (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("D", "B"), ("D", "C")):
        P.append((f"{a} / Rule", f"{b} / Rule"))
    # 실험 2
    for a, b in (("PPO-R3", "Rule"), ("SAC-R3", "Rule"), ("SAC-R3", "PPO-R3"), ("RPPO-R3", "PPO-R3"), ("RPPO-R3", "Rule")):
        P.append((f"HL* / {a}", f"HL* / {b}"))
    # 실험 3
    for a, b in (("R2", "R1"), ("R3", "R1"), ("R4", "R1"), ("R3", "R2"), ("R4", "R3"), ("R4", "R2")):
        P.append((f"HL* / {n}-{a}", f"HL* / {n}-{b}"))
    for r in cb.REWARDS:
        P.append((f"HL* / {n}-{r}", "HL* / Rule"))
    # 실험 4
    P += [("HL* / Rule", "A / Rule"), ("B / Rule", "A / Rule"), ("HL* / Rule", "B / Rule")]
    # 추가 실험: PPO 장기 학습
    for x in ("0.5M", "1M", "1.5M", "2M"):
        P += [(f"HL* / PPO-R3 {x}", "HL* / Rule"), ("HL* / SAC-R3", f"HL* / PPO-R3 {x}")]
    P += [("HL* / PPO-R3 2M", "HL* / PPO-R3"), ("HL* / PPO-R3 2M", "HL* / PPO-R3 1M")]
    P = [(a, b) for a, b in dict.fromkeys(P) if a in pol and b in pol]
    D = cb.diffs(d, P, list(cb.COND), VALS)
    D.to_csv(os.path.join(cb.RES, "diffs.csv"), index=False)
    print(s[["policy", "cond", "picks", "picks_lo", "picks_hi", "frac", "cleared", "miss_rate", "drop_rate", "time_per_pick", "attempts",
             "grip_F", "off_frac"]].round(3).to_string(index=False))
    print()
    print(D[D.val == "succ"].round(3).to_string(index=False))
