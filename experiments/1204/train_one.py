"""학습 1개 실행.  python train_one.py <이름> <시드>   (이름은 CONFIGS 의 키, 결과: models/<이름>_s<시드>.pt)"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rl import train  # noqa: E402

MAIN = dict(level="mixed")
_m = dict(shapes=("sphere", "cube", "box"), size=(0.04, 0.06), mass=(0.05, 0.9), friction=(0.15, 1.0))
DR = [dict(_m, pit=q) for q in ((0.11, 0.11), (0.13, 0.13), (0.15, 0.15), (0.11, 0.18), (0.20, 0.12), (0.20, 0.20))]
STEPS = int(os.environ.get("STEPS", 20_000))

# 예비 실험: 알고리즘마다 설정 3개 x 시드 2개 (학습 시드 100, 101 / 검증 시드 300~)
PILOT = {
    "pilot_dqn_a": ("dqn", dict(double=True)), "pilot_dqn_b": ("dqn", dict(double=True, lr=1e-3, tau=0.02)),
    "pilot_dqn_c": ("dqn", dict(double=True, updates=2, eps_frac=0.2)),
    "pilot_a2c_a": ("a2c", dict(n=5)), "pilot_a2c_b": ("a2c", dict(n=5, lr=2e-3, T=5)), "pilot_a2c_c": ("a2c", dict(n=5, lr=7e-4, T=5, ent=0.003)),
    "pilot_ppo_a": ("ppo", {}), "pilot_ppo_b": ("ppo", dict(T=64, lr=5e-4)), "pilot_ppo_c": ("ppo", dict(T=64, lr=1e-3, ent=0.003)),
}


def hp():
    """예비 실험에서 고른 설정 (select_hp.py 가 저장)"""
    f = os.path.join(HERE, "chosen_hp.json")
    return json.load(open(f)) if os.path.exists(f) else dict(dqn={}, a2c={}, ppo={})


def configs():
    H = hp()
    D, A, P = H["dqn"], H["a2c"], H["ppo"]
    D = {k: v for k, v in D.items() if k != "double"}
    A = {k: v for k, v in A.items() if k != "n"}
    C = dict(PILOT)
    C.update({
        # 실험 2
        "dqn": ("dqn", D), "ddqn": ("dqn", dict(D, double=True)), "a2c_n1": ("a2c", dict(A, n=1)), "a2c_n5": ("a2c", dict(A, n=5)),
        "ppo": ("ppo", P),
        # 실험 4 (장기 보상): dqn(γ=0.99), a2c_n1/n5, ppo(λ=0.95) 는 실험 2 것을 같이 쓴다
        "ddqn_g0": ("dqn", dict(D, double=True, gamma=0.0)), "ddqn_g90": ("dqn", dict(D, double=True, gamma=0.9)),
        "a2c_n3": ("a2c", dict(A, n=3)), "ppo_l0": ("ppo", dict(P, lam=0.0)), "ppo_l100": ("ppo", dict(P, lam=1.0)),
        "ppo_g0": ("ppo", dict(P, gamma=0.0)),
    })
    # 실험 5: 오프라인 사전학습 -> 온라인 미세조정 (1만 시도).  {s} 는 학습 시드
    off = os.path.join(HERE, "exp5_offline")
    C["ft_cql"] = ("dqn", dict(D, double=True, eps0=0.1, init=f"{off}/models/mixed_cql_s{{s}}.pt", data=f"{off}/data/mixed.npz"), MAIN, 10_000)
    C["ft_bc"] = ("ppo", dict(P, init=f"{off}/models/expert_bc_s{{s}}.pt", vwarm=5), MAIN, 10_000)
    # 실험 3: SAC 운반과 함께 학습 / 실험 6: Domain Randomization
    low = os.path.join(HERE, "exp3_ablation", "chosen_low.json")
    for a in ("ddqn", "dqn", "a2c_n5", "a2c_n1", "ppo"):
        if os.path.exists(low):
            C[a + "_sac"] = (*C[a][:2], dict(MAIN, low=dict(kind="sac", path=json.load(open(low))["path"])))
        C[a + "_dr"] = (*C[a][:2], dict(MAIN, layout_mix=DR, n_objects=(6, 12)))
    return C


if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    algo, h, *rest = configs()[name]
    env_cfg, steps = (list(rest) + [MAIN, STEPS][len(rest):])[:2]
    h = dict(h)
    if "init" in h:
        h["init"] = h["init"].format(s=seed)
    if "data" in h:
        from rl import Data
        n = len(np.load(h["data"])["a"])
        h["data"] = Data.load(h["data"], cap=n + steps)
    sub = "pilot" if name.startswith("pilot") else "models"
    train(algo, os.path.join(HERE, sub, f"{name}_s{seed}"), seed, steps, env_cfg, h, every=0 if sub == "pilot" else 2500)
