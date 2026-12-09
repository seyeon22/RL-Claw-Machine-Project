"""실험 2 의 Randomized SAC: 1204 운반 SAC 와 똑같이 이전 실험 SAC(history_s<시드>)에서 시작해 20만 스텝 더 학습하되,
매판 물리 특성(질량·마찰)과 외부 충격 세기를 무작위로 바꾼다.   python train_dr_sac.py <시드>
1204 train_low_sac.py 와 다른 점은 학습 환경뿐이다 (물체 선택 = Accessible 규칙, 4개 병렬 환경, 같은 SAC 설정).

무작위화 범위 (평가 조건 Heavy / Slippery / Strong shock 를 덮는다 -> 이 조건들은 Randomized SAC 에게는 '본 적 있는 범위'):
  배치 4종 중 하나: mixed 그대로 / 무거움 0.4~1.0kg / 미끄러움 μ 0.12~0.4 / 넓게 0.05~1.0kg, μ 0.12~1.0
  충격: 확률 U(0.5, 1.0), 세기 10 ~ U(25, 50) m/s²
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import c1206 as C  # noqa: E402
from pile_env import LEVELS  # noqa: E402
from rules import rule  # noqa: E402

M0 = LEVELS["mixed"]
DR = [dict(M0), dict(M0, mass=(0.4, 1.0)), dict(M0, friction=(0.12, 0.4)), dict(M0, mass=(0.05, 1.0), friction=(0.12, 1.0))]


class DRLowTrainEnv(gym.Env):
    def __init__(self):
        self.h = C.make_env("partial", level="mixed", layout_mix=DR)
        self.pick = rule("accessible")
        self.observation_space, self.action_space = self.h.low.observation_space, self.h.low.action_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = seed if seed is not None else int(self.np_random.integers(1, 2 ** 30))
        r = np.random.default_rng(s + 7)
        self.h.low.push_prob = float(r.uniform(0.5, 1.0))
        self.h.low.push_accel = (10.0, float(r.uniform(25.0, 50.0)))
        o = self.h.reset(s)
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
    out = os.path.join(HERE, "models", f"dr_sac_s{seed}")
    if os.path.exists(out + ".zip"):
        sys.exit(0)
    torch.set_num_threads(1)
    env = make_vec_env(DRLowTrainEnv, 4, seed=50_000 + 1000 * seed, vec_env_cls=SubprocVecEnv)
    model = SAC.load(C.tasks.OLD_SAC.replace("_s0", f"_s{seed}"), env=env, device="cuda" if torch.cuda.is_available() else "cpu", seed=seed)
    t0 = time.time()
    model.learn(int(os.environ.get("LOW_STEPS", 200_000)), reset_num_timesteps=True)
    model.save(out)
    print(f"{(time.time() - t0) / 60:.1f} min, 최근 리턴 {np.mean([x['r'] for x in model.ep_info_buffer]):.1f}")
    env.close()
