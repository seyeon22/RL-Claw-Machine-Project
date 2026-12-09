"""검증 시드(300~)로 다음 단계에 쓸 것을 고른다.  python choose.py rule|low|rl|offline   (평가 시드 10000~ 은 쓰지 않음)"""
import glob
import json
import os
import sys

from evaluate import HERE, MAIN, RULES, W, nets
from run import evaluate

V = range(300, 500)


def save(name, obj):
    json.dump(obj, open(os.path.join(HERE, name), "w"), indent=1, ensure_ascii=False)
    print(name, obj)


what = sys.argv[1]
if what == "rule":
    d = evaluate([(n, p, MAIN, V) for n, p in RULES.items()]).groupby("label").ret.mean()
    print(d.round(1))
    p = RULES[d.idxmax()]
    save("best_rule.json", dict(label=d.idxmax(), name=p["name"], w=p.get("w"), ret=float(d.max())))
elif what == "low":
    B = json.load(open(os.path.join(HERE, "best_rule.json")))
    R = dict(kind="rule", name=B["name"], **({"w": B["w"]} if B.get("w") else {}))
    P = sorted(glob.glob(os.path.join(HERE, "exp3_ablation", "models", "low_sac_s?.zip")))
    d = evaluate([(p, R, dict(MAIN, low=dict(kind="sac", path=p)), V) for p in P]).groupby("label").ret.mean()
    print(d.round(1).to_string())
    save("exp3_ablation/chosen_low.json", dict(path=d.idxmax(), ret=float(d.max())))
else:
    N = nets("models", "*") if what == "rl" else nets("exp5_offline/models", "*")
    ok = (lambda n: n in ("dqn", "ddqn", "a2c_n1", "a2c_n5", "ppo")) if what == "rl" else (lambda n: "dagger" not in n and "teacher" not in n)
    d = evaluate([(f"{n}@{s}", p, MAIN, V[:100]) for n, ss in N.items() if ok(n) for s, p in ss.items()])
    d["name"] = d.label.str.split("@").str[0]
    m = d.groupby("name").ret.mean().sort_values(ascending=False)
    print(m.round(1).to_string())
    save(f"best_{what}.json", dict(name=m.index[0], ret=float(m.iloc[0])))
