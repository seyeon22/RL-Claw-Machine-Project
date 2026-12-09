"""실험 2 준비: 학습된 History SAC / Probe+History SAC 의 평균 행동을 뽑는다 (튜닝 시드 200~299, 학습 분포 Train-dist).
 - Phase rule      : 단계별 평균 힘·속도
 - Phase-time rule : 단계 x 단계 경과 시간(0.1초 칸)별 평균 힘·속도 (칸에 20스텝 미만이면 단계 평균)
 - Ablation 평균값 : 단계별 물체 반응 관측(상대 위치, 접촉, 미끄러짐)의 평균, Probing 특성의 평균
학습 시드마다 따로 뽑는다 (규칙 s 는 SAC s 를 흉내 냄).   -> results/derived.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ca  # noqa: E402
from claw_env import PHASES  # noqa: E402

RES = os.path.join(HERE, "results")
CACHE = os.path.join(RES, "extract.jsonl")
BIN, NBIN = 0.1, 30


def derive(g):
    out = {"phase": {}, "phase_time": {}, "means": {}}
    for ph in PHASES:
        h = g[g.ph == ph]
        if not len(h):
            h = g[g.ph == "APPROACH"]
        Fm, vm = float(h.F.mean()), float(h.v.mean())
        out["phase"][ph] = [Fm, vm]
        b = np.minimum((h.pt / BIN).astype(int), NBIN - 1)
        tab = []
        for i in range(NBIN):
            x = h[b == i]
            tab.append([float(x.F.mean()), float(x.v.mean())] if len(x) >= 20 else [Fm, vm])
        out["phase_time"][ph] = tab
        out["means"][ph] = np.mean(np.array(h.fr.tolist()), 0).tolist() if len(h) else [0.0] * 8
    pf = np.array(g.pf.tolist())
    done = pf[:, 0] > 0
    out["pmean"] = pf[done, 1:6].mean(0).tolist() if done.any() else None
    out["n_steps"] = int(len(g))
    return out


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    P = ca.policies()
    J = []
    for v, n in (("hist", "History SAC"), ("probe", "Probe+History SAC")):
        for s, pol in P[n].items():
            J.append((f"{v}_s{s}", ca.C.HEUR, ca.cfg("Train-dist", pol), range(200, 300)))
    ca.evaluate(J, CACHE, rec="step", chunk=5)
    st = pd.read_json(CACHE.replace(".jsonl", "_step.jsonl"), lines=True)
    st = st[~st.pr]                       # Probing 구간은 정책이 아니라 고정값이 움직이므로 뺀다
    D = {lab: derive(g) for lab, g in st.groupby("label")}
    json.dump(D, open(os.path.join(RES, "derived.json"), "w"))
    for lab, x in D.items():
        print(lab, {ph: [round(a, 2) for a in x["phase"][ph]] for ph in PHASES})
