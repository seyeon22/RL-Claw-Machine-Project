"""운반 규칙(힘·속도·반응)을 적재 환경(mixed)에서 다시 고른다. 튜닝 시드 200~, 선택은 Accessible 규칙으로 고정 -> low_rule.json"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from run import evaluate  # noqa: E402
from tasks import RULE  # noqa: E402

sp0 = RULE["speeds"]
SP = {"기존": sp0, "하강 느리게": dict(sp0, v_descend=0.4), "들기 느리게": dict(sp0, lift_v0=0.2, lift_v1=0.5),
      "둘 다 느리게": dict(sp0, v_descend=0.4, lift_v0=0.2, lift_v1=0.5)}
C = {}
for (n, s), F, re in itertools.product(SP.items(), (4.0, 6.0, 8.0, 10.0), (0, 1)):
    if re and F == 10:
        continue
    C[f"{n} F{F:.0f} {'반응' if re else ''}"] = dict(kind="po_rule", F=F, speeds=s, **({"react": RULE["react"]} if re else {}))
acc = dict(kind="rule", name="accessible")
d = evaluate([(n, acc, dict(level="mixed", low=c), range(200, 240)) for n, c in C.items()])
top = d.groupby("label").ret.mean().sort_values(ascending=False).index[:6]
d2 = evaluate([(n, acc, dict(level="mixed", low=C[n]), range(240, 400)) for n in dict.fromkeys(list(top) + ["기존 F6 "])])
m = d2.groupby("label").ret.mean().sort_values(ascending=False)
print(d.groupby("label")[["ret", "succ", "miss", "drop", "force", "attempts"]].mean().sort_values("ret").round(1).to_string())
print(m.round(1).to_string())
json.dump(dict(name=m.index[0], spec=C[m.index[0]], tune_return=float(m.iloc[0])), open(os.path.join(os.path.dirname(HERE), "low_rule.json"), "w"),
          indent=1, ensure_ascii=False)
