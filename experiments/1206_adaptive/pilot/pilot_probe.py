"""예비 실험: 초기 들어올림(Probing)에서 물체마다 반응이 충분히 다르게 '관측' 되는가?   python pilot/pilot_probe.py
학습 분포(Train-dist), 튜닝 시드 200~359 (160판), 상위 선택 = 튜닝한 규칙, Probing 이후 운반 = Tuned rule(8N).
Probing 조건 F x v x T 12개 + Probing 없음.

평가 (시도별, Probing 이 끝난 시도만):
- 어려움 = log(질량/마찰). 고정 힘으로 잡을 때 필요한 힘은 질량/마찰에 비례한다.
- 각 반응 특성과 어려움의 Spearman 상관, '어려운 물체(상위 25%)' 판별 AUC, 이후 운반 중 낙하 예측 AUC
- 측정값(카메라 잡음·지연) 과 실제 값(PyBullet 정답)을 함께 계산 -> 물리 신호가 없는지, 센서 때문에 안 보이는지 구분
- 5개 특성을 모두 쓴 로지스틱 회귀의 교차검증 AUC
선택 기준 (미리 정함): 측정값 로지스틱 AUC(어려운 물체) 가 가장 높은 조건 중, 리턴이 Probing 없음보다 3점 넘게 낮지 않은 것.
-> pilot/probe.json, pilot/summary.csv"""
import itertools
import warnings
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ca  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = range(200, 360)
CACHE = os.path.join(HERE, "pilot.jsonl")
FEATS = ["sag", "dev", "dmax", "dopen", "contact"]
GRID = {f"F{F:g} v{v:g} T{T:g}": dict(F=F, v=v, T=T) for F, v, T in itertools.product((4.0, 6.0, 8.0), (0.15, 0.4), (0.3, 0.6))}


def cv_auc(X, y):
    if min(y.sum(), len(y) - y.sum()) < 10:
        return np.nan
    p = cross_val_predict(LogisticRegression(max_iter=2000), (X - X.mean(0)) / (X.std(0) + 1e-9), y, cv=5, method="predict_proba")[:, 1]
    return auc(y, p)


def auc(y, x):
    return roc_auc_score(y, x) if 0 < y.mean() < 1 else np.nan


if __name__ == "__main__":
    jobs = [("none", ca.C.HEUR, ca.cfg("Train-dist", dict(low=ca.LOW_RULE)), SEEDS)]
    jobs += [(n, ca.C.HEUR, ca.cfg("Train-dist", dict(low=ca.LOW_RULE, adapt=dict(probe=p))), SEEDS) for n, p in GRID.items()]
    ep = ca.evaluate(jobs, CACHE, rec="att", chunk=8)
    at = ca.load_att(CACHE)
    at["hard_x"] = np.log(at.m / at.mu)
    q75 = at.hard_x.quantile(0.75)
    rows = []
    for n in ["none"] + list(GRID):
        e = ep[ep.label == n]
        r = dict(probe=n, ret=e.ret.mean(), succ=e.succ.mean(), drop=e["drop"].mean(), force=e.force.mean(), time_per_succ=e.dt.sum() / e.succ.sum())
        a = at[at.label == n]
        if n != "none":
            done = a[a.pf.str[0] > 0].copy()
            r.update(n_att=len(a), probe_done=len(done) / len(a), lost_in_probe=(a.probe_end & ((a.air + a.miss + a["drop"]) > 0)).mean())
            y_hard = (done.hard_x > q75).astype(int).values
            y_air = (done.air > 0).astype(int).values
            r["air_rate"] = y_air.mean()
            for src, col in (("meas", "pf"), ("true", "ptrue")):
                X = np.array(done[col].tolist())[:, 1:] if src == "meas" else np.array(done[col].tolist())
                for j, f in enumerate(FEATS):
                    r[f"rho_{f}_{src}"] = spearmanr(X[:, j], done.hard_x).correlation
                    r[f"auc_{f}_{src}"] = auc(y_hard, X[:, j])
                r[f"logit_hard_{src}"] = cv_auc(X, y_hard)
                r[f"logit_air_{src}"] = cv_auc(X, y_air)
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(HERE, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S[["probe", "ret", "succ", "drop", "force", "time_per_succ", "lost_in_probe", "air_rate", "logit_hard_meas", "logit_hard_true",
             "logit_air_meas", "logit_air_true"]].round(3).to_string())
    print("\n== 특성별 Spearman(어려움)  measured / true")
    print(S[["probe"] + [f"rho_{f}_{s}" for f in FEATS for s in ("meas", "true")]].round(2).to_string())
    base = S.ret.iloc[0]
    ok = S[(S.probe != "none") & (S.ret >= base - 3)]
    best = ok.sort_values("logit_hard_meas", ascending=False).iloc[0]
    key = max(FEATS, key=lambda f: abs(best[f"auc_{f}_meas"] - 0.5))
    out = dict(GRID[best.probe], name=best.probe, key=key, key_auc=float(best[f"auc_{key}_meas"]), logit_hard_meas=float(best.logit_hard_meas),
               logit_hard_true=float(best.logit_hard_true), ret=float(best.ret), ret_none=float(base),
               thresholds={f"q{q}": float(np.quantile(np.array(at[(at.label == best.probe) & (at.pf.str[0] > 0)].pf.tolist())[:, FEATS.index(key) + 1], q / 100))
                           for q in (50, 60, 70, 80, 90)})
    # Probing 규칙용 위험 점수: 선택한 조건의 측정 특성 5개로 '어려운 물체' 를 예측하는 로지스틱 회귀 (튜닝 시드 데이터로만 맞춤)
    dn = at[(at.label == best.probe) & (at.pf.str[0] > 0)]
    X = np.array(dn.pf.tolist())[:, 1:]
    mu_, sd_ = X.mean(0), X.std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000).fit((X - mu_) / sd_, (dn.hard_x > q75).astype(int))
    sc = lr.predict_proba((X - mu_) / sd_)[:, 1]
    out["score"] = dict(mean=mu_.tolist(), sd=sd_.tolist(), w=lr.coef_[0].tolist(), b=float(lr.intercept_[0]))
    out["thresholds_score"] = {f"q{q}": float(np.quantile(sc, q / 100)) for q in (50, 60, 70, 80, 90)}
    json.dump(out, open(os.path.join(HERE, "probe.json"), "w"), indent=1, ensure_ascii=False)
    print("\n선택:", out)
