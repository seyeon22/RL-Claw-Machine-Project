"""실험 2 행동 분석: 정책이 물체마다 힘·속도를 다르게 쓰는가?   python exp2_verify/behavior.py
시도별 기록(ca.REC_CONDS 조건)을 쓴다. 실제 질량·마찰은 정책에게 주지 않았고, 여기서 연구자가 행동을 해석할 때만 쓴다.
 - 어려움 z = log(질량/마찰) 을 조건 안에서 표준화 (고정 힘으로 잡을 때 필요한 힘 ∝ 질량/마찰)
 - 기울기: 운반 중 평균 힘(F_carry)·속도(v_carry)·들기 힘(F_lift) 을 z 에 회귀한 기울기 (z 1 표준편차당 N 또는 m/s)
     95% CI 는 에피소드(학습 시드 x 평가 판) 단위 bootstrap
 - 어려운 물체(z 상위 25%) - 쉬운 물체(하위 25%) 의 힘·속도·낙하율 차이 (경계는 조건마다 모든 정책의 시도를 합쳐 정함)
 - 미끄러짐 반응: 운반 중 측정된 미끄러짐이 3cm 를 처음 넘은 시도에서, 직전 3스텝 대비 직후 3스텝의 힘·속도 변화
-> results/behavior.csv"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ca  # noqa: E402

RES = os.path.join(HERE, "results")
POLS = ["Fixed 8N (tuned)", "Probing rule", "Phase-time rule (History SAC)", "Phase-time rule (Probe+History SAC)", "SAC", "Randomized SAC",
        "History SAC", "Probe+History SAC", "History SAC-Ablation", "Probe+History SAC-Ablation", "SAC-Full (ref)"]


def slope(g, y, n=1000, seed=0):
    g = g[g[y].notna()]
    if len(g) < 30:
        return np.nan, np.nan, np.nan
    keys = g.ep.values
    uk, inv = np.unique(keys, return_inverse=True)
    z, v = g.z.values, g[y].values
    b = np.polyfit(z, v, 1)[0]
    r = np.random.default_rng(seed)
    idx = [np.flatnonzero(inv == i) for i in range(len(uk))]
    bs = []
    for _ in range(n):
        j = np.concatenate([idx[i] for i in r.integers(len(uk), size=len(uk))])
        bs.append(np.polyfit(z[j], v[j], 1)[0])
    return b, *np.percentile(bs, [2.5, 97.5])


if __name__ == "__main__":
    a = ca.load_att(ca.EVAL)
    a = a[a.seed >= 10000].copy()
    a[["name", "ts"]] = a.label.str.rsplit("@", n=1, expand=True)
    a[["policy", "cond"]] = a.name.str.split("|", expand=True)
    a = a[a.policy.isin(POLS)]
    a["hx"] = np.log(a.m / a.mu)
    a["ep"] = a.ts.astype(str) + "_" + a.seed.astype(str)
    R = []
    for c, gc in a.groupby("cond"):
        mu_, sd_ = gc.hx.mean(), gc.hx.std()
        q1, q3 = gc.hx.quantile([0.25, 0.75])
        for p, g in gc.groupby("policy"):
            g = g.assign(z=(g.hx - mu_) / sd_)
            hard, easy = g[g.hx >= q3], g[g.hx <= q1]
            row = dict(cond=c, policy=p, n_att=len(g))
            for y in ("F_carry", "v_carry", "F_lift"):
                row[f"slope_{y}"], row[f"slope_{y}_lo"], row[f"slope_{y}_hi"] = slope(g, y)
                row[f"hard_{y}"], row[f"easy_{y}"] = hard[y].mean(), easy[y].mean()
            carried = lambda x: x[x.F_lift.notna()]  # noqa: E731   (들어 올리기 시작한 시도)
            row["air_hard"], row["air_easy"] = carried(hard).air.mean(), carried(easy).air.mean()
            row["succ_hard"], row["succ_easy"] = hard.succ.mean(), easy.succ.mean()
            sl = g[g.slip_t.notna()] if "slip_t" in g else g.iloc[:0]
            row["slip_frac"] = len(sl) / max(len(carried(g)), 1)
            row["dF_slip"], row["dv_slip"] = (sl.F_post - sl.F_pre).mean(), (sl.v_post - sl.v_pre).mean()
            R.append(row)
    B = pd.DataFrame(R)
    B.to_csv(os.path.join(RES, "behavior.csv"), index=False)
    pd.set_option("display.width", 300)
    cols = ["cond", "policy", "n_att", "slope_F_carry", "slope_F_carry_lo", "slope_F_carry_hi", "hard_F_carry", "easy_F_carry", "slope_v_carry",
            "hard_v_carry", "easy_v_carry", "air_hard", "air_easy", "slip_frac", "dF_slip", "dv_slip"]
    print(B[cols].round(3).to_string())
