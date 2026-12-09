"""CQL α, IQL (τ, β), Offline DQN / BC 학습률 선택: mixed 데이터, 학습 시드 100, 검증 시드 300~399"""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from run import evaluate  # noqa: E402

G = {"bc": [dict(lr=3e-4), dict(lr=1e-3), dict(lr=3e-4, updates=4000)],
     "dqn": [dict(lr=3e-4), dict(lr=1e-3), dict(lr=3e-4, updates=4000)],
     "cql": [dict(cql=0.1), dict(cql=0.3), dict(cql=1.0)],
     "iql": [dict(tau_iql=0.7, beta=3.0), dict(tau_iql=0.9, beta=3.0), dict(tau_iql=0.7, beta=10.0)]}
P = [subprocess.Popen([sys.executable, os.path.join(HERE, "train.py"), "mixed", a, str(s), f"_{i}", json.dumps(h)])
     for a in G for i, h in enumerate(G[a]) for s in (100,)]
[p.wait() for p in P]
d = evaluate([(os.path.basename(p)[:-3], dict(kind="net", path=p), dict(level="mixed"), range(300, 400))
              for p in sorted(glob.glob(os.path.join(HERE, "tune", "*.pt")))])
m = d.groupby("label").ret.mean()
print(m.round(1).to_string())
ch = {a: G[a][max(range(3), key=lambda i: m[f"mixed_{a}_{i}_s100"])] for a in G}
print(ch)
json.dump(ch, open(os.path.join(HERE, "chosen_hp.json"), "w"), indent=1)
