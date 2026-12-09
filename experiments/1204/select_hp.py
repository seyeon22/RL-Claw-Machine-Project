"""예비 실험 결과로 알고리즘별 하이퍼파라미터를 고른다 (검증 시드 300~399) -> chosen_hp.json"""
import glob
import json
import os

from run import evaluate
from train_one import PILOT

HERE = os.path.dirname(os.path.abspath(__file__))
jobs = [(os.path.basename(p)[:-3], dict(kind="net", path=p), dict(level="mixed"), range(300, 400))
        for p in sorted(glob.glob(os.path.join(HERE, "pilot", "*.pt")))]
d = evaluate(jobs)
d["cfg"] = d.label.str.replace(r"_s\d+$", "", regex=True)
print(d.groupby("label").ret.mean().round(1).to_string())
m = d.groupby("cfg").ret.mean()
m.to_csv(os.path.join(HERE, "pilot", "summary.csv"))
ch = {a: PILOT[m[[c for c in m.index if f"_{a}_" in c]].idxmax()][1] for a in ("dqn", "a2c", "ppo")}
print(ch)
json.dump(ch, open(os.path.join(HERE, "chosen_hp.json"), "w"), indent=1)
