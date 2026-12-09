"""하위 운반 제어 학습 (실험 2·3).   python train_low.py <ppo|sac|rppo> <R1|R2|R3|R4> <시드>  -> models/low_<algo>_<rew>_s<시드>.zip

세 알고리즘은 같은 관측(현재 프레임 1개, 41차원), 같은 행동 범위(F 1~10N, v 0.05~1.0 m/s), 같은 보상, 같은 학습 분포,
같은 환경 상호작용량(LOW_STEPS 제어 스텝, 4개 병렬 환경)을 쓴다. 모두 처음부터 학습한다.
상위 정책 = 실험 1 의 검증 배치에서 가장 많이 뽑은 정책 (results/hl_choice.json) 으로 고정.
  ppo  : SB3 PPO (1207 과 같은 설정: n_steps 512, batch 256, epoch 10, log_std −1, 보상만 VecNormalize)
  sac  : SB3 SAC (lr 3e-4, batch 256, buffer 50만, 학습 시작 1만, 엔트로피 자동, 병렬 스텝마다 1회 갱신)
  rppo : sb3_contrib RecurrentPPO (PPO 와 같은 설정 + LSTM 128)
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb  # noqa: E402


class TrainEnv(gym.Env):
    """한 스텝 = 제어 0.1초. 시도가 끝나면 고정된 상위 정책이 다음 (물체, 후보) 를 고른다."""

    def __init__(self, rew="R3", hl=None, cond="Main"):
        c = dict(cb.COND[cond])
        self.h = cb.make_env(reward=rew, **c)
        self.hl = cb.build_hl(hl)
        e = self.h.low
        self.observation_space, self.action_space = e.observation_space, e.action_space

    def _status(self):
        e = self.h.low
        done = e.target is None or not e.valid().any()
        trunc = not done and self.h.t() >= self.h.budget
        return done, trunc

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = seed if seed is not None else int(self.np_random.integers(1, 2 ** 30))
        o = self.h.reset(s)
        return self.h.choose(self.hl(o, self.h)), {}

    def step(self, a):
        e = self.h.low
        o, r, term, _, info = e.step(a)
        done, trunc = self._status()
        done = done or term
        if not (done or trunc) and e.need_choice:
            o = self.h.choose(self.hl(self.h.obs(), self.h))
        return o, r, done, trunc, {"succ": float(e.stats["successes"]), "miss": float(e.n_miss), "air": float(e.n_air + e.n_bounce)}


def model_path(algo, rew, seed):
    return os.path.join(cb.MODELS, f"low_{algo}_{rew}_s{seed}.zip")


if __name__ == "__main__":
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    algo, rew, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out = os.environ.get("OUT") or model_path(algo, rew, seed)
    if os.path.exists(out):
        sys.exit(0)
    os.makedirs(cb.MODELS, exist_ok=True)
    hl = json.load(open(os.environ.get("HL_CHOICE") or os.path.join(cb.RES, "hl_choice.json")))["spec"]
    torch.set_num_threads(1)
    steps = int(os.environ.get("LOW_STEPS", 1_000_000))
    tag = f"{algo}_{rew}_s{seed}"
    env = make_vec_env(TrainEnv, 4, seed=90_000 + 1000 * seed, vec_env_cls=SubprocVecEnv, env_kwargs=dict(rew=rew, hl=hl),
                       vec_env_kwargs=dict(start_method="fork"), monitor_dir=os.environ.get("MON") or os.path.join(HERE, "logs", "monitor", tag),
                       monitor_kwargs=dict(info_keywords=("succ", "miss", "air")))
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    pk = dict(seed=seed, learning_rate=3e-4, gamma=cb.GAMMA, gae_lambda=0.95, n_steps=512, clip_range=0.2, ent_coef=0.0, batch_size=256,
              n_epochs=10)
    if algo == "ppo":
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=cb.GAMMA)
        model = PPO("MlpPolicy", env, device="cpu", policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0), **pk)
    elif algo == "rppo":
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=cb.GAMMA)
        model = RecurrentPPO("MlpLstmPolicy", env, device=gpu, policy_kwargs=dict(net_arch=[256, 256], lstm_hidden_size=128,
                                                                                    log_std_init=-1.0), **pk)
    else:
        model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=500_000, batch_size=256, tau=0.005, gamma=cb.GAMMA, train_freq=1,
                    gradient_steps=1, ent_coef="auto", learning_starts=10_000, policy_kwargs=dict(net_arch=[256, 256]), device=gpu,
                    seed=seed)
    t0 = time.time()
    cbk = None
    if os.environ.get("CKPT"):          # 중간 저장: CKPT="500000,1000000" -> <out>_500000.zip ...
        from stable_baselines3.common.callbacks import BaseCallback

        class Ckpt(BaseCallback):
            def __init__(self, at):
                super().__init__()
                self.at = sorted(at)

            def _on_step(self):
                while self.at and self.num_timesteps >= self.at[0]:
                    self.model.save(out.replace(".zip", f"_{self.at.pop(0)}.zip"))
                return True
        cbk = Ckpt([int(x) for x in os.environ["CKPT"].split(",")])
    model.learn(steps, callback=cbk)
    model.save(out)
    print(f"{(time.time() - t0) / 60:.1f} min, 최근 리턴 {np.mean([x['r'] for x in model.ep_info_buffer]):.1f}", flush=True)
    env.close()
