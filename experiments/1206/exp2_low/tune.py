"""실험 2 튜닝 (튜닝 시드 200~, 상위 선택 = Optimized heuristic 고정)
 A. Adaptive rule: 후보 16개를 mixed 에서만 고른다 (SAC 가 mixed 에서 학습된 것과 같은 조건) -> results/adaptive.json
 B. 조건별 재튜닝 규칙(참고용): 조건마다 후보 28개 중 1위. 실제로는 조건을 미리 알아야 하므로 '규칙이 할 수 있는 최선' 의 근사 -> results/oracle_rule.json
 1단계 80판(200~279)으로 상위 4개를 고르고 2단계 160판(280~439)으로 최종 선택."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cond import ADAPT, COND, LOW_RULE, POOL, C, cfg  # noqa: E402

CACHE = os.path.join(HERE, "results", "tune.jsonl")


def pick(tag, cond, cands, extra=()):
    d = C.evaluate([(f"{tag}|{cond}|{n}", C.HEUR, cfg(cond, s), range(200, 280)) for n, s in cands.items()], cache=CACHE)
    m1 = d.groupby("label").ret.mean().sort_values(ascending=False)
    top = [x.split("|")[2] for x in m1.index[:4]] + list(extra)
    top = list(dict.fromkeys(top))
    d2 = C.evaluate([(f"{tag}|{cond}|{n}", C.HEUR, cfg(cond, cands.get(n, LOW_RULE)), range(200, 440)) for n in top], cache=CACHE)
    m = d2.groupby("label").ret.mean().sort_values(ascending=False)
    print(f"--- {tag} {cond}\n" + m1.round(1).head(8).to_string() + "\n 2단계 (240판)\n" + m.round(1).to_string(), flush=True)
    return m.index[0].split("|")[2], float(m.iloc[0])


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    n, r = pick("adapt", "Mixed", dict(ADAPT, **{"Tuned F8": LOW_RULE}))
    json.dump(dict(name=n, spec=dict(ADAPT, **{"Tuned F8": LOW_RULE})[n], tune_return=r), open(os.path.join(HERE, "results", "adaptive.json"), "w"),
              indent=1, ensure_ascii=False)
    out = {}
    for c in COND:
        n, r = pick("oracle", c, POOL)
        out[c] = dict(name=n, spec=POOL[n], tune_return=r)
    json.dump(out, open(os.path.join(HERE, "results", "oracle_rule.json"), "w"), indent=1, ensure_ascii=False)
