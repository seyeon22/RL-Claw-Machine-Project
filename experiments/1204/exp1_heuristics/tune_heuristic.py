"""Optimized Heuristic 의 가중치를 튜닝 시드(200~)에서 무작위 탐색으로 고른다 -> heuristic.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from run import evaluate  # noqa: E402

rng = np.random.default_rng(1)
W = [dict(block=1.0, above=1.0, z=1.0, dbin=0.1, fails=0.3, edge=0.0)]
for _ in range(59):
    W.append(dict(block=1.0, above=float(rng.choice([0, 0.3, 1, 2])), z=float(rng.choice([0, 0.5, 1, 2, 4])),
                  dbin=float(rng.choice([0, 0.1, 0.5, 1])), fails=float(rng.choice([0, 0.1, 0.3, 1])),
                  edge=float(rng.choice([-1, -0.3, 0, 0.3, 1]))))
cfg = dict(level="mixed")
d = evaluate([(str(i), dict(kind="rule", name="heuristic", w=w), cfg, range(200, 240)) for i, w in enumerate(W)])
top = d.groupby("label").ret.mean().sort_values(ascending=False).index[:8]
d2 = evaluate([(i, dict(kind="rule", name="heuristic", w=W[int(i)]), cfg, range(240, 400)) for i in top])
m = d2.groupby("label").ret.mean().sort_values(ascending=False)
best = W[int(m.index[0])]
print(m.round(1).to_string(), "\ndefault (1차)", d[d.label == "0"].ret.mean().round(1), "\n", best)
json.dump(dict(w=best, tune_return=float(m.iloc[0])), open(os.path.join(os.path.dirname(HERE), "heuristic.json"), "w"), indent=1)
