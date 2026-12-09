"""규칙 튜닝 (계획서 9절 2번). 기준 = 판당 성공 개수 (튜닝 시드만 사용, 최종 평가 배치는 보지 않음).
  1단계 하위 운반 규칙: 힘 6/8/10N x 운반 속도 3종 x 하강 속도 2종 = 18개, 상위 = 기본 가중치 규칙 A. 200판 -> 상위 4개 400판
       -> results/low_rule.json
  2단계 상위 규칙 A (가운데만 집기): 물체 점수 가중치 격자 72개 x 100판 -> 상위 5개 400판
  3단계 상위 규칙 B (기하학적 최적 위치): A 의 물체 가중치 + 후보 비용(오프셋·가장자리) 과 막힘 가중치 격자 30개 x 200판 -> 상위 5개 400판
       -> results/hl_rules.json  {"A": {"w":...}, "B": {"w":...}}
"""
import itertools
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb  # noqa: E402

SP0 = cb.ca.SP0
CARRY = {"slow": dict(SP0, lift_v0=0.2, lift_v1=0.5, trans_v0=0.4, v_transport=0.6),
         "base": dict(SP0),
         "fast": dict(SP0, lift_v0=0.6, lift_v1=1.0, lift_ramp=0.2, trans_v0=1.0, v_transport=1.0, v_lower=1.0)}
CACHE = os.path.join(cb.RES, "tune.jsonl")


def run(cands, seeds, tag):
    """cands: {이름: (상위 spec, 하위 spec)}"""
    J = [(f"{n}|{tag}@0", hl, dict(low=low), seeds) for n, (hl, low) in cands.items()]
    d = cb.load(cb.evaluate(J, CACHE))
    d = d[d.seed.isin(list(seeds))]
    return d.groupby("policy").agg(picks=("succ", "mean"), ret=("ret", "mean"), miss=("miss", "mean"), air=("air", "mean"),
                                   att=("attempts", "mean")).sort_values("picks", ascending=False)


def two_stage(cands, n1, seeds1, top, tag):
    s1 = run(cands, seeds1, tag)
    keep = list(s1.index[:top])
    s2 = run({k: cands[k] for k in keep}, list(cb.TUNE_SEEDS) + list(cb.TUNE2_SEEDS), tag)
    print(f"\n== {tag}: 1단계 상위 10 ({len(seeds1)}판)\n" + s1.head(10).round(3).to_string())
    print(f"-- 상위 {top}, 400판\n" + s2.round(3).to_string(), flush=True)
    return s1, s2


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    os.makedirs(cb.RES, exist_ok=True)
    out = {}
    # 1단계: 하위 운반 규칙
    hlA0 = dict(kind="rule", w=cb.W_DEFAULT, mode="center")
    LOW = {f"F{F:.0f} carry-{cn} desc{vd}": cb.fixed(F, dict(cs, v_descend=vd, v_empty=1.0))
           for F, (cn, cs), vd in itertools.product((6.0, 8.0, 10.0), CARRY.items(), (0.6, 1.0))}
    s1, s2 = two_stage({k: (hlA0, v) for k, v in LOW.items()}, 200, list(cb.TUNE_SEEDS), 4, "low")
    best_low = s2.index[0]
    s1.join(s2, rsuffix="_400").to_csv(os.path.join(cb.RES, "tune_low.csv"))
    json.dump(dict(name=best_low, spec=LOW[best_low], picks_400=float(s2.picks.iloc[0])),
              open(os.path.join(cb.RES, "low_rule.json"), "w"), indent=1, ensure_ascii=False)
    low = LOW[best_low]

    # 2단계: 규칙 A 의 물체 점수
    WA = {}
    for b, ab, cv, z, db in itertools.product((0.5, 1.0, 2.0), (0.0, 0.5, 1.0), (0.0, 1.0), (0.0, 0.5), (0.0, 0.3)):
        WA[f"A b{b} ab{ab} cv{cv} z{z} db{db}"] = dict(cb.W_DEFAULT, block=b, above=ab, cov=cv, z=z, dbin=db, fails=0.5)
    s1, s2 = two_stage({k: (dict(kind="rule", w=w, mode="center"), low) for k, w in WA.items()}, 100, list(cb.TUNE_SEEDS)[:100], 5, "A")
    wA = WA[s2.index[0]]
    s1.join(s2, rsuffix="_400").to_csv(os.path.join(cb.RES, "tune_A.csv"))
    out["A"] = dict(name=s2.index[0], w=wA, picks_400=float(s2.picks.iloc[0]))

    # 3단계: 규칙 B 의 후보 비용
    WB = {}
    for off, edge, bm in itertools.product((0.0, 0.1, 0.3, 1.0, 3.0), (0.0, 0.5, 1.0), (1.0, 2.0)):
        WB[f"B off{off} edge{edge} bx{bm}"] = dict(wA, off=off, edge=edge, block=wA["block"] * bm)
    s1, s2 = two_stage({k: (dict(kind="rule", w=w, mode="geo"), low) for k, w in WB.items()}, 200, list(cb.TUNE_SEEDS), 5, "B")
    s1.join(s2, rsuffix="_400").to_csv(os.path.join(cb.RES, "tune_B.csv"))
    out["B"] = dict(name=s2.index[0], w=WB[s2.index[0]], picks_400=float(s2.picks.iloc[0]))
    json.dump(out, open(os.path.join(cb.RES, "hl_rules.json"), "w"), indent=1, ensure_ascii=False)
    print("\nchosen:", best_low, "|", out["A"]["name"], "|", out["B"]["name"])
