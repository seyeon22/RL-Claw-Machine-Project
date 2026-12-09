"""튜닝된 운반 규칙(8N)에서도 선택 순서가 중요한지 다시 확인 (튜닝 시드)"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from run import *
from pile_env import LEVELS
H = dict(kind="rule", name="heuristic", w=json.load(open(os.path.join(os.path.dirname(HERE), "heuristic.json")))["w"])
P = {n: dict(kind="rule", name=n) for n in ("random", "nearest", "highest", "accessible")}
P["heur"] = H
if len(sys.argv) > 1:
    P["look1"] = dict(kind="lookahead", base=H, depth=1, samples=4)
    P["look3"] = dict(kind="lookahead", base=H, depth=3, samples=4)
L = {"medium": LEVELS["medium"], "hard .11": LEVELS["hard"], ".13": dict(pit=(.13, .13)), ".15": dict(pit=(.15, .15)), ".18": dict(pit=(.18, .18)), "mixed": LEVELS["mixed"]}
if len(sys.argv) > 1: L = {k: L[k] for k in sys.argv[1].split(",")}
d = evaluate([(f"{l}|{n}", p, dict(level=c), range(200, 260 if len(sys.argv) < 2 else 236)) for l, c in L.items() for n, p in P.items()], chunk=3)
d[["w", "pol"]] = d.label.str.split("|", expand=True)
for c in ("ret", "succ", "miss", "attempts"): print(c); print(d.pivot_table(index="w", columns="pol", values=c)[list(P)].round(2))
