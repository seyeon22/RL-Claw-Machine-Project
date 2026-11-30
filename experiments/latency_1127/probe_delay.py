"""
탐침: 지연이 무작위일 때 관측만으로 '지금 지연이 얼마인지' 알 수 있나?
SAC-RandomDelay (4프레임, 시드 0) 를 지연 U(0,200)ms (에피소드마다) 에서 60판 굴리며 원시 관측을 기록하고,
운반(LIFT/TRANSPORT/LOWER) 스텝에서 실제 지연 d 를 관측으로 예측하는 회귀 (Ridge / MLP, 에피소드 단위 5겹 교차검증).
  입력 = 현재 프레임만 / 4프레임 전체 / 4프레임 + 단순 특징 (측정 위치 - 집게 위치 와 집게 속도의 비율)
지연 정보가 관측 안에 있다면 History 가 DelayAware 와 비슷해야 한다.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lat_task import lat_env  # noqa: E402,F401
from common.runner import EVAL_SEED, evaluate, model_env_kwargs  # noqa: E402

OUT = os.path.join(HERE, "results")
FD = 33     # partial 프레임 크기 (가속도 제한 포함)


def main():
    p = os.path.join(HERE, "models", "rd_hard_s0.zip")
    kw = model_env_kwargs(p, dict(env="latency", delay_range=(0.0, 0.2), delay_mode="episode"))
    jobs = [("probe|rd_hard s0", {"kind": "sac", "path": p}, kw, range(EVAL_SEED, EVAL_SEED + 60))]
    _, tdf = evaluate(jobs, int(os.environ.get("NPROC", 12)), record="obs", cache=os.path.join(OUT, "cache_probe_delay"))
    # 에피소드 지연 = 같은 시드로 환경을 다시 만들어 뽑는 대신, 지연 RNG 규칙 (시드 + 555,555) 을 그대로 재현
    d_ep = {s: int(round(np.random.default_rng(s + 555_555).uniform(0.0, 0.2) * 240)) / 240 for s in tdf.seed.unique()}
    tdf["delay"] = tdf.seed.map(d_ep)
    t = tdf[tdf.phase.isin(["LIFT", "TRANSPORT", "LOWER"])].copy()
    O = t[[f"o{i}" for i in range(FD * 4)]].values
    y = t.delay.values
    groups = t.seed.values
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # 손으로 만든 특징: 운반 중 측정 미끄러짐 ≈ -집게 속도 x d  ->  d_hat = -<slip, v>/|v|^2
    rel = O[:, 28:31] / 20.0
    v = O[:, 3:6]
    vv = (v * v).sum(1)
    feat = np.where(vv > 0.01, -(rel * v).sum(1) / np.maximum(vv, 1e-6), 0.0)[:, None]
    sets = {"current frame": O[:, :FD], "4 frames": O, "4 frames + lag feature": np.hstack([O, feat]),
            "lag feature only": np.hstack([feat, (vv > 0.01)[:, None]])}
    rows = []
    gkf = GroupKFold(5)
    for name, X in sets.items():
        for mname, mk in (("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))),
                          ("mlp", lambda: make_pipeline(StandardScaler(), MLPRegressor((128, 128), max_iter=300,
                                                                                         early_stopping=True,
                                                                                         random_state=0)))):
            pred = cross_val_predict(mk(), X, y, cv=gkf, groups=groups)
            r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            mae = np.abs(pred - y).mean() * 1000
            # 에피소드 평균 예측 (지연은 에피소드마다 고정)
            ep = pd.DataFrame(dict(s=groups, p=pred, y=y)).groupby("s").mean()
            r2e = 1 - ((ep.p - ep.y) ** 2).sum() / ((ep.y - ep.y.mean()) ** 2).sum()
            rows.append(dict(inputs=name, model=mname, r2_step=r2, mae_ms=mae, r2_episode_mean=r2e, n=len(y)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "probe_delay_r2.csv"), index=False)


if __name__ == "__main__":
    main()
