"""실험 3 의 운반 SAC: 이전 실험의 SAC 를 적재 환경(mixed)에서 이어 학습한다. 물체 선택은 Accessible 규칙.
   python train_low_sac.py <시드>"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rules import rule  # noqa: E402
from tasks import OLD_SAC, make_env  # noqa: E402


class LowTrainEnv(gym.Env):
    """한 스텝 = 제어 0.1초. 시도가 끝날 때마다 규칙이 다음 물체를 고른다."""

    def __init__(self):
        self.h = make_env("mixed")
        self.pick = rule("accessible")
        self.observation_space, self.action_space = self.h.low.observation_space, self.h.low.action_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        o = self.h.reset(seed if seed is not None else int(self.np_random.integers(1, 2 ** 30)))
        return self.h.low.force_target(self.pick(o)), {}

    def step(self, a):
        e = self.h.low
        o, r, term, _, info = e.step(a)
        done = term or e.target is None or not e.valid().any()
        trunc = not done and self.h.t() >= self.h.budget
        if not done and not trunc and e.need_choice:
            o = e.force_target(self.pick(self.h.obs()))
        return o, r, done, trunc, {}


if __name__ == "__main__":
    from stable_baselines3 import SAC
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv
    seed = int(sys.argv[1])
    out = os.path.join(HERE, "models", f"low_sac_s{seed}")
    if os.path.exists(out + ".zip"):
        sys.exit(0)
    torch.set_num_threads(1)
    env = make_vec_env(LowTrainEnv, 4, seed=50_000 + 1000 * seed, vec_env_cls=SubprocVecEnv)
    model = SAC.load(OLD_SAC.replace("_s0", f"_s{seed}"), env=env, device="cuda" if torch.cuda.is_available() else "cpu", seed=seed)
    t0 = time.time()
    model.learn(int(os.environ.get("LOW_STEPS", 200_000)), reset_num_timesteps=True)
    model.save(out)
    print(f"{(time.time() - t0) / 60:.1f} min, 최근 리턴 {np.mean([x['r'] for x in model.ep_info_buffer]):.1f}")
    env.close()
