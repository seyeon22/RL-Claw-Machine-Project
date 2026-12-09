"""실험 1 의 새 SAC 학습.   python train.py <hist|probe|full> <시드>
1206 Randomized SAC 와 같은 조건에서 '관측(과 Probing)' 만 바꾼다:
  같은 출발점 = 이전 실험 SAC(history_s<시드>), 같은 학습 분포(질량·마찰·충격 무작위화), 같은 시드 규칙, 같은 SAC 설정, 같은 20만 스텝.
  - hist  (History SAC)          : 최근 8프레임 (기존 4). 각 프레임에 직전 명령 힘·속도 포함
  - probe (Probing+History SAC)  : 8프레임 + Probing 반응 6차원, CLOSE~LIFT 처음 0.3초는 Probing(8N, 0.4m/s) 으로 고정
  - full  (SAC-Full, 참고)        : 4프레임 + 실제 질량·마찰 (실제 기계에서는 알 수 없음)
출발점 옮기기: 기존 입력 132차원(4프레임)의 가중치와 Adam 상태는 그대로 복사하고, 새 입력의 가중치는 0 으로 둔다.
-> 학습 시작 시점에는 이전 SAC 와 똑같이 행동하고, 새 정보를 쓸지는 학습이 정한다."""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ca  # noqa: E402
from rules import rule  # noqa: E402

N_OLD = 132


class TrainEnv(gym.Env):
    """1206 DRLowTrainEnv 와 같다 (한 스텝 = 제어 0.1초, 물체 선택 = Accessible 규칙). 환경 설정만 variant 에 따라 다르다."""

    def __init__(self, variant):
        c = ca.cfg("Train-dist", dict(low=ca.LOW_RULE, **ca.VARIANTS[variant]))
        c.pop("low")
        self.h = ca.make_env(low=ca.LOW_RULE, **c)
        self.pick = rule("accessible")
        self.observation_space, self.action_space = self.h.low.observation_space, self.h.low.action_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = seed if seed is not None else int(self.np_random.integers(1, 2 ** 30))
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


def widen(t_old, shape_new, D):
    """첫 층 가중치(또는 그 Adam 상태): actor (256, 132) -> (256, D),  critic (256, 134=132+행동2) -> (256, D+2)"""
    if tuple(t_old.shape) == tuple(shape_new):
        return t_old.clone()
    t = torch.zeros(shape_new, dtype=t_old.dtype)
    t[:, :N_OLD] = t_old[:, :N_OLD]
    if t_old.shape[1] == N_OLD + 2:
        t[:, D:D + 2] = t_old[:, N_OLD:]
    return t


def transplant(new, old):
    D = new.observation_space.shape[0]
    so, sn = old.policy.state_dict(), new.policy.state_dict()
    new.policy.load_state_dict({k: widen(so[k].cpu(), sn[k].shape, D) for k in sn})
    new.log_ent_coef.data.copy_(old.log_ent_coef.data.to(new.device))
    for name in ("actor", "critic"):
        on, oo = getattr(new, name).optimizer, getattr(old, name).optimizer
        pn = [p for g in on.param_groups for p in g["params"]]
        st = oo.state_dict()
        for i, p in enumerate(pn):
            s = st["state"].get(i)
            if s is not None:
                for k in ("exp_avg", "exp_avg_sq"):
                    s[k] = widen(s[k].cpu(), p.shape, D)
        on.load_state_dict(st)
    new.ent_coef_optimizer.load_state_dict(old.ent_coef_optimizer.state_dict())


if __name__ == "__main__":
    from stable_baselines3 import SAC
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv
    variant, seed = sys.argv[1], int(sys.argv[2])
    out = os.path.join(ca.MODELS, f"{variant}_s{seed}")
    if os.path.exists(out + ".zip"):
        sys.exit(0)
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = make_vec_env(TrainEnv, 4, seed=50_000 + 1000 * seed, vec_env_cls=SubprocVecEnv, env_kwargs=dict(variant=variant))
    old = SAC.load(ca.OLD_SAC.replace("_s0", f"_s{seed}"), device=dev)
    model = SAC("MlpPolicy", env, learning_rate=old.learning_rate, buffer_size=old.buffer_size, batch_size=old.batch_size, tau=old.tau,
                gamma=old.gamma, train_freq=1, gradient_steps=1, ent_coef="auto", target_entropy=old.target_entropy,
                learning_starts=old.learning_starts, policy_kwargs=old.policy_kwargs, device=dev, seed=seed)
    transplant(model, old)
    # 확인: 새 입력이 0 이면 이전 SAC 와 같은 행동
    o = np.random.default_rng(0).normal(size=(5, N_OLD)).astype(np.float32)
    o_new = np.c_[o, np.zeros((5, model.observation_space.shape[0] - N_OLD), np.float32)]
    gap = np.abs(model.predict(o_new, deterministic=True)[0] - old.predict(o, deterministic=True)[0]).max()
    print(f"시작 행동 차이 (0 이어야 함): {gap:.2e}", flush=True)
    t0 = time.time()
    model.learn(int(os.environ.get("LOW_STEPS", 200_000)), reset_num_timesteps=True)
    model.save(out)
    print(f"{(time.time() - t0) / 60:.1f} min, 최근 리턴 {np.mean([x['r'] for x in model.ep_info_buffer]):.1f}")
    env.close()
