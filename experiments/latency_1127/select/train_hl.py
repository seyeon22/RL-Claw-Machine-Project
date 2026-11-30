"""
실험 3: 상위 정책 (어떤 물체를 집을지) 을 PPO 로 학습. 하위 = SAC-Grasp (partial_obs_1126 시드 0, 고정) 또는 규칙 + servo.
한 스텝 = 물체 1개 시도. 제한 시간 8초, 물체 5종 (난이도 고정, 점수 매판 무작위 1~5).

    python train_hl.py --seed 0 --low sac_grasp --steps 30000
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sel_common import LOW, low_kwargs  # noqa: E402
from common.select_env import SelectClawEnv  # noqa: E402

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

BUDGET = 8.0


class EpLog(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.f = open(path, "w")
        self.f.write("t,ep_return,score,max_score,acquired,drops,invalid\n")
        self.n = 0
        self.ret = None

    def _on_step(self):
        import numpy as np
        if self.ret is None:
            self.ret = np.zeros(len(self.locals["dones"]))
        self.ret += self.locals["rewards"]
        for i, d in enumerate(self.locals["dones"]):
            if d:
                info = self.locals["infos"][i]
                self.f.write(f"{self.num_timesteps},{self.ret[i]:.3f},{info['score']},{info['max_score']},"
                             f"{info['acquired']},{info['drops']},{info['invalid']}\n")
                self.ret[i] = 0
                self.n += 1
                if self.n % 200 == 0:
                    self.f.flush()
                    print(f"[{self.num_timesteps}] episodes {self.n}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--low", choices=list(LOW), default="sac_grasp")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--n-envs", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = os.path.join(HERE, "models")
    os.makedirs(out, exist_ok=True)
    tag = f"hl_{args.low}_s{args.seed}"
    if os.path.exists(os.path.join(out, tag + ".zip")):
        print(f"[{tag}] already done -> skip")
        return
    env = make_vec_env(SelectClawEnv, n_envs=args.n_envs, seed=args.seed,
                       env_kwargs=dict(low_spec=LOW[args.low], low_kwargs=low_kwargs(), budget=BUDGET),
                       vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", learning_rate=3e-4, n_steps=256, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, ent_coef=0.01, verbose=0,
                policy_kwargs=dict(net_arch=[128, 128]))
    t0 = time.time()
    cb = EpLog(os.path.join(out, tag + "_training.csv"))
    model.learn(args.steps, callback=cb)
    cb.f.close()
    model.save(os.path.join(out, tag))
    print(f"[{tag}] done in {(time.time() - t0) / 60:.1f} min")
    env.close()


if __name__ == "__main__":
    main()
