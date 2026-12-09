"""규칙 튜닝: 새 RL 들과 같은 학습 분포(Train-dist) 에서 고른다 (튜닝 시드 200~, 상위 선택 = 튜닝한 규칙 고정).
 1단계 80판(200~279) 으로 상위 4개, 2단계 240판(200~439) 으로 최종 선택 (1206 tune.py 와 같은 방식)
 - Fixed (DR-tuned)    : 1206 의 고정 규칙 후보 28개
 - Adaptive (DR-tuned) : 1206 의 반응형 후보 16개 중에서 고름 (반응 없는 Tuned F8 은 비교용으로 2단계에 함께)
 - Probing (DR-tuned)  : Probing(8N, 0.4m/s, 0.3초) 후 반응 통계 > 임계값이면 '힘 F_hi + 느린 속도', 아니면 '힘 F_lo + 기본 속도'
       통계 = 처짐(sag) 또는 위험 점수(score), 임계값 = pilot 분포의 50/70/90 백분위, (F_lo, F_hi) 5쌍, 느린 속도 2종 -> 60개
       + 대조: Probing 만 하고 전환하지 않음 (F 6 / 8)
-> results/rules.json"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "1206", "exp2_low"))
import ca  # noqa: E402
from cond import ADAPT, POOL  # noqa: E402   (1206 후보 그대로)

CACHE = os.path.join(HERE, "results", "tune.jsonl")
P = ca.PROBE
PROBE_CANDS = {}
for key, q, (lo, hi), (sn, sp) in itertools.product(("sag", "score"), (50, 70, 90), ((4, 8), (4, 10), (6, 8), (6, 10), (8, 10)),
                                                     (("느리게", ca.SP_SLOW), ("많이 느리게", ca.SP_SLOW2))):
    th = P["thresholds" if key == "sag" else "thresholds_score"][f"q{q}"]
    PROBE_CANDS[f"{key} q{q} F{lo}->{hi} {sn}"] = dict(kind="probe_rule", F_lo=float(lo), F_hi=float(hi), key=key, th=th, sp_lo=ca.SP0, sp_hi=sp,
                                                       **({"score": P["score"]} if key == "score" else {}))
for F in (6, 8):
    PROBE_CANDS[f"전환 없음 F{F}"] = dict(kind="probe_rule", F_lo=float(F), F_hi=float(F), key="sag", th=1e9)
FAMILIES = {"fixed": (POOL, {}), "adaptive": (dict(ADAPT, **{"Tuned F8": ca.LOW_RULE}), {}),
            "probing": (PROBE_CANDS, dict(probe={k: P[k] for k in ("F", "v", "T")}))}


def pick(fam):
    cands, adapt = FAMILIES[fam]
    J = lambda names, seeds: [(f"{fam}|{n}", ca.C.HEUR, ca.cfg("Train-dist", dict(low=cands[n], adapt=adapt)), seeds) for n in names]  # noqa: E731
    d = ca.evaluate(J(cands, range(200, 280)), CACHE, chunk=8)
    m1 = d[d.seed < 280].groupby("label").ret.mean().sort_values(ascending=False)     # 캐시에 2단계 시드가 있어도 1단계는 80판만
    ref = ["Tuned F8"] if fam == "adaptive" else []       # 반응형 규칙은 반응하는 후보 중에서 고르고, 반응 없는 Tuned F8 은 비교용으로만 함께 잰다
    top = [x.split("|", 1)[1] for x in m1.index if x.split("|", 1)[1] not in ref][:4]
    d2 = ca.evaluate(J(top + ref, range(200, 440)), CACHE, chunk=8)
    m = d2[d2.seed < 440].groupby("label").ret.mean().sort_values(ascending=False)
    print(f"--- {fam}\n" + m1.round(1).head(10).to_string() + "\n 2단계 (240판)\n" + m.round(1).to_string(), flush=True)
    m_sel = m[[x.split("|", 1)[1] not in ref for x in m.index]]
    n = m_sel.index[0].split("|", 1)[1]
    out = dict(name=n, spec=cands[n], adapt=adapt, tune_return=float(m_sel.iloc[0]), stage1=m1.round(2).to_dict(), stage2=m.round(2).to_dict())
    if ref:
        out["note"] = f"반응 없는 Tuned F8 = {m[f'{fam}|Tuned F8']:.1f} (반응형 1위보다 {'높음' if m[f'{fam}|Tuned F8'] > m_sel.iloc[0] else '낮음'})"
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = {f: pick(f) for f in FAMILIES}
    json.dump(out, open(os.path.join(HERE, "results", "rules.json"), "w"), indent=1, ensure_ascii=False)
