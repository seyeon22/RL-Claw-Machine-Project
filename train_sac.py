from __future__ import annotations

import argparse
import csv
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList  # noqa: E402

from claw_env import GAMMA, REWARDS, ClawGymEnv  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


# 공통 (SAC / PPO / RPPO)
def train_args(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--reward", default="R3", choices=list(REWARDS), help="보상 설정 (기본 R3: +20 성공, −10 집기 실패, −5 낙하)")
    ap.add_argument("--seed", type=int, default=0, help="학습 시드 (보고서: 0, 1, 2)")
    ap.add_argument("--steps", type=int, default=500_000, help="환경 상호작용 수 = 제어 스텝 (보고서: 50만)")
    ap.add_argument("--n-envs", type=int, default=4, help="병렬 환경 수 (보고서: 4)")
    ap.add_argument("--out", default=None, help="저장 경로 (기본 runs/<algo>_<reward>_s<seed>.zip)")
    ap.add_argument("--checkpoints", default=None, help="중간 저장 스텝, 예: 500000,1000000 -> <out>_500000.zip ...")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    return ap


def device_for(args, default_gpu: bool) -> str:
    if args.device != "auto":
        return args.device
    return "cuda" if default_gpu and torch.cuda.is_available() else "cpu"


def make_train_env(args, tag: str, norm_reward: bool):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    sub = args.n_envs > 1
    env = make_vec_env(ClawGymEnv, args.n_envs, seed=90_000 + 1000 * args.seed, env_kwargs=dict(reward=args.reward),
                       vec_env_cls=SubprocVecEnv if sub else DummyVecEnv, vec_env_kwargs=dict(start_method="fork") if sub else None,
                       monitor_dir=os.path.join(ROOT, "runs", "monitor", tag), monitor_kwargs=dict(info_keywords=("succ", "miss", "air")))
    if norm_reward:
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=GAMMA)
    return env


class Progress(BaseCallback):
    def __init__(self, every=20_000):
        super().__init__()
        self.every, self.next = every, every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            B = list(self.model.ep_info_buffer)
            if B:
                m = {k: np.mean([x[k] for x in B]) for k in ("succ", "miss", "air", "r")}
                print(f"[{self.num_timesteps:8d} steps] 최근 {len(B)}판: 성공 {m['succ']:.2f}  집기 실패 {m['miss']:.2f}  "
                      f"낙하 {m['air']:.2f}  리턴 {m['r']:.1f}", flush=True)
        return True


class Checkpoints(BaseCallback):
    def __init__(self, out, at):
        super().__init__()
        self.out, self.at = out, sorted(at)

    def _on_step(self):
        while self.at and self.num_timesteps >= self.at[0]:
            self.model.save(self.out.replace(".zip", f"_{self.at.pop(0)}.zip"))
        return True


def run_training(algo: str, args, build_model, norm_reward: bool):
    torch.set_num_threads(1)
    tag = f"{algo}_{args.reward}_s{args.seed}"
    out = os.path.abspath(args.out or os.path.join(ROOT, "runs", f"{tag}.zip"))
    if os.path.exists(out):
        raise SystemExit(f"{out} 이 이미 있습니다. --out 으로 다른 경로를 주세요.")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = make_train_env(args, os.path.basename(out)[:-4], norm_reward)     # 모니터 로그: runs/monitor/<모델 이름>/
    model = build_model(env)
    cbs = [Progress()]
    if args.checkpoints:
        cbs.append(Checkpoints(out, [int(x) for x in args.checkpoints.split(",")]))
    print(f"학습: {algo.upper()} 보상 {args.reward} {REWARDS[args.reward]}  시드 {args.seed}  {args.steps:,} 스텝  "
          f"병렬 {args.n_envs}  device {model.device}", flush=True)
    t0 = time.time()
    model.learn(args.steps, callback=CallbackList(cbs))
    model.save(out)
    with open(out[:-4] + ".json", "w") as f:
        json.dump(dict(algo=algo, **vars(args), minutes=round((time.time() - t0) / 60, 1)), f, indent=1)
    B = list(model.ep_info_buffer)
    print(f"완료 {(time.time() - t0) / 60:.1f}분 -> {out}" + (f"  (최근 리턴 {np.mean([x['r'] for x in B]):.1f})" if B else ""))
    env.close()
    return out


#  SAC
def main():
    ap = train_args("SAC 로 집게 힘·속도 학습")
    args = ap.parse_args()

    def build(env):
        from stable_baselines3 import SAC
        return SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=500_000, batch_size=256, tau=0.005, gamma=GAMMA, train_freq=1,
                   gradient_steps=1, ent_coef="auto", learning_starts=10_000, policy_kwargs=dict(net_arch=[256, 256]),
                   device=device_for(args, default_gpu=True), seed=args.seed)
    run_training("sac", args, build, norm_reward=False)


# 이전 과제(흩어진 공)의 학습 로그 콜백. experiments/ 의 이전 학습 코드(common/train.py 등)가 import 하므로 그대로 둠
class EpisodeCSVLogger(BaseCallback):
    FIELDS = ["episode", "timesteps", "return", "length", "success_rate", "acquired", "n_objects",
              "drops", "sim_time", "mean_grip_force", "wall_time"]

    def __init__(self, path: str, print_every: int = 20):
        super().__init__()
        self.path = path
        self.print_every = print_every
        self.ep = 0
        self.ret = None
        self.len = None
        self.recent = []

    def _on_training_start(self):
        n = self.training_env.num_envs
        self.ret = np.zeros(n)
        self.len = np.zeros(n, dtype=int)
        self.t0 = time.time()
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()

    def _on_step(self) -> bool:
        rewards, dones, infos = self.locals["rewards"], self.locals["dones"], self.locals["infos"]
        self.ret += rewards
        self.len += 1
        for k, done in enumerate(dones):
            if not done:
                continue
            info = infos[k]
            self.ep += 1
            row = dict(episode=self.ep, timesteps=self.num_timesteps, length=int(self.len[k]),
                       success_rate=info["success_rate"], acquired=info["acquired"], n_objects=info["n_objects"],
                       drops=info["drops"], sim_time=round(info["sim_time"], 2),
                       mean_grip_force=round(info["mean_grip_force"], 2), wall_time=round(time.time() - self.t0, 1))
            row["return"] = round(float(self.ret[k]), 3)
            self.w.writerow(row)
            self.f.flush()
            self.recent.append(row)
            self.ret[k], self.len[k] = 0.0, 0
            if self.ep % self.print_every == 0:
                r = self.recent[-self.print_every:]
                print(f"[ep {self.ep:5d} | t={self.num_timesteps:7d}] "
                      f"return={np.mean([x['return'] for x in r]):7.2f}  "
                      f"success={np.mean([x['success_rate'] for x in r]):.2f}  "
                      f"drops={np.mean([x['drops'] for x in r]):.2f}  "
                      f"time={np.mean([x['sim_time'] for x in r]):5.1f}s  "
                      f"force={np.mean([x['mean_grip_force'] for x in r]):5.1f}N", flush=True)
        return True

    def _on_training_end(self):
        self.f.close()


if __name__ == "__main__":
    main()
