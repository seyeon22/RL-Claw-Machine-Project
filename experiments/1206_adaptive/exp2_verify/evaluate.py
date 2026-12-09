"""실험 2 평가: SAC 가 정말 물체 반응에 적응하는가? (추가 학습 없음)
 - Fixed 4~10N 고정 힘 (기본 속도) : 힘-낙하 경계선 (Fixed 8N = Tuned rule)
 - Phase rule / Phase-time rule    : 학습 시드별 SAC 의 평균 행동 재생 (extract.py)
 - SAC-Ablation                    : 과거 물체 반응 관측과 Probing 특성을 평균값으로 바꿈 (현재 프레임은 그대로)
 대상: History SAC 와 Probe+History SAC.  조건 6개 x 300판.   -> results/summary.csv, diffs.csv, frontier.csv"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ca  # noqa: E402

RES = os.path.join(HERE, "results")
CONDS = ["Easy", "Mixed", "Heavy", "Slippery", "Strong shock", "Train-dist"]
FIX = {F: ("Fixed 8N (tuned)" if F == 8 else f"Fixed {F}N") for F in (4, 5, 6, 7, 8, 9, 10)}
SRC = {"History SAC": "hist", "Probe+History SAC": "probe"}


def policies():
    P = ca.policies()
    D = ca.js(os.path.join(RES, "derived.json"))
    for F, n in FIX.items():
        if F != 8:
            P[n] = {0: dict(low=ca.fixed(F))}
    for name, v in SRC.items():
        for s, pol in P[name].items():
            x = D[f"{v}_s{s}"]
            env_only = {k: pol[k] for k in ("low_over", "adapt") if k in pol}
            P.setdefault(f"Phase rule ({name})", {})[s] = dict(low=dict(kind="table", table=x["phase"]), **env_only)
            P.setdefault(f"Phase-time rule ({name})", {})[s] = dict(low=dict(kind="table", table=x["phase_time"], bin_dt=0.1), **env_only)
            P.setdefault(f"{name}-Ablation", {})[s] = dict(low=dict(kind="sac_abl", path=pol["low"]["path"], means=x["means"], hist=8,
                                                                    pmean=x["pmean"] if v == "probe" else None), **env_only)
    return P


ORDER = list(FIX.values()) + [f"{k} ({n})" for n in SRC for k in ("Phase rule", "Phase-time rule")] + list(SRC) + [f"{n}-Ablation" for n in SRC]


def frontier(s):
    """고정 힘 규칙의 (낙하율 -> 평균 힘), (성공률 -> 평균 힘) 경계선에서 RL 과 같은 낙하율/성공률을 내는 데 필요한 힘을 보간."""
    R = []
    for c, g in s.groupby("cond"):
        fx = g[g.policy.isin(FIX.values())].sort_values("grip_F")
        for _, r in g[~g.policy.isin(FIX.values())].iterrows():
            row = dict(cond=c, policy=r.policy, grip_F=r.grip_F, drop_rate=r.drop_rate, succ_rate=r.succ_rate)
            for key in ("drop_rate", "succ_rate"):
                x, y = fx[key].values, fx.grip_F.values
                o = np.argsort(x)
                row[f"F_fixed_same_{key}"] = float(np.interp(r[key], x[o], y[o], left=np.nan, right=np.nan))
                row[f"saving_{key}"] = row[f"F_fixed_same_{key}"] - r.grip_F
            R.append(row)
    return pd.DataFrame(R)


if __name__ == "__main__":
    P = policies()
    d = ca.run(ca.jobs(ORDER, CONDS, P))
    s = ca.C.summarize(d, ("policy", "cond"))
    s.to_csv(os.path.join(RES, "summary.csv"), index=False)
    pd.set_option("display.width", 300)
    for v in ("ret", "succ_rate", "drop_rate", "grip_F", "time_per_succ"):
        t = s.pivot_table(index="policy", columns="cond", values=v)
        print(f"\n== {v}\n" + t.reindex([o for o in ORDER if o in t.index])[CONDS].round(3 if "rate" in v else 1).to_string())
    pairs = []
    for n in SRC:
        pairs += [(n, f"Phase rule ({n})"), (n, f"Phase-time rule ({n})"), (n, f"{n}-Ablation"), (n, "Fixed 6N"), (n, "Fixed 8N (tuned)")]
    D = ca.diffs(d, pairs, CONDS, ("ret", "ret_noforce"))
    D.to_csv(os.path.join(RES, "diffs.csv"), index=False)
    print("\n== 차이 (95% CI)\n" + D[D.val == "ret"].round(1).to_string())
    f = frontier(s)
    f.to_csv(os.path.join(RES, "frontier.csv"), index=False)
    print("\n== 같은 낙하율/성공률의 고정 힘 규칙 대비 힘 절약 [N]\n" + f.round(2).to_string())
