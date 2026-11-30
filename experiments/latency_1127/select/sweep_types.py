"""실험 3 준비: (질량, 마찰) 격자에서 1회 시도 성공률 (튜닝 시드). 물체 종류 난이도를 고르는 데 사용."""
from __future__ import annotations
import itertools, os, sys
from multiprocessing import get_context
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sel_common import LOW, low_kwargs  # noqa: E402
from common.select_env import SelectClawEnv, hl_rule  # noqa: E402

def work(args):
    low, m, f, seeds = args
    env = SelectClawEnv(LOW[low], low_kwargs(), budget=1e9, types=[("x", m, f, 1.0)] * 5)
    pol = hl_rule("random"); rows = []
    for s in seeds:
        obs, _ = env.reset(seed=s); done = False
        while not done:
            k = pol(obs, env); a0 = env.low.acquired[k]; t0 = env.t()
            obs, r, done, _, info = env.step(k)
            rows.append(dict(low=low, mass=m, fric=f, success=int(env.low.acquired[k] and not a0), dt=env.t() - t0))
    env.close(); return rows

if __name__ == "__main__":
    tasks = [(low, m, f, list(range(220, 224))) for low in LOW for m, f in itertools.product((0.3, 0.45, 0.6), (0.3, 0.35, 0.4, 0.5))]
    with get_context("fork").Pool(int(os.environ.get("NPROC", 4))) as pool:
        df = pd.DataFrame(sum(pool.map(work, tasks), []))
    df.to_csv(os.path.join(HERE, "sweep_types.csv"), index=False)
    print(df.groupby(["low", "mass", "fric"]).agg(p=("success", "mean"), t=("dt", "mean"), n=("dt", "size")).unstack("fric").round(2).to_string())
