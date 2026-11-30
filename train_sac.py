"""
train_sac.py
============
SAC (Stable-Baselines3) 로 집게 힘/이동 속도 정책 학습. 학습은 p.DIRECT (GUI 없음).

과제 기본값: 공, 집게 힘 4N 고정 (RL 은 이동 속도만 결정), 배출구 16cm, 운반 중 충격, 집는 위치 오차 0~3cm
권장 순서 (물체 1개로 먼저 검증 -> 6~10개로 확장, 실제 기계처럼 질량/마찰/크기는 관측 안 함)
    python train_sac.py --num-objects 1    --timesteps 30000  --no-object-props --slip-obs --name sac_push_1obj
    python train_sac.py --num-objects 6-10 --timesteps 300000 --no-object-props --slip-obs --name sac_push --init results/sac_push_1obj.zip
충격 없는 과제: --push-prob 0 --grasp-offset 0
이전 과제 (큐브, 힘도 RL 이 결정, 상자 26cm):  --variable-force --shape cube --bin-inner 0.26 --no-chute
    (--robot panda 로 이전 Panda 로봇팔 버전 학습)

결과
    results/<name>.zip                   학습된 모델
    results/<name>_training_rewards.csv  에피소드별 리턴/성공률/낙하/시간/평균 힘
    results/<name>_checkpoints/          중간 체크포인트
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from baseline import add_task_args, parse_num_objects, task_kwargs
from claw_env import ClawEnv

try:
    import tensorboard  # noqa: F401  (있으면 results/tb 에 로그)
    HAS_TB = True
except ImportError:
    HAS_TB = False


class EpisodeCSVLogger(BaseCallback):
    """에피소드가 끝날 때마다 CSV 한 줄 기록 + 주기적으로 콘솔 요약."""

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-objects", type=str, default="6-10", help="'1' 또는 '3-5'")
    ap.add_argument("--robot", choices=["gantry", "panda"], default="gantry", help="gantry=천장 집게, panda=로봇팔")
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=4, help="병렬 시뮬레이션 수 (SubprocVecEnv)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", type=str, default="sac_claw")
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--init", type=str, default=None, help="이어서 학습할 모델 (.zip), 예: 1개 물체로 학습한 모델")
    ap.add_argument("--max-force", type=float, default=None, help="집게 최대 힘 [N] (기본 gantry 10, panda 50)")
    ap.add_argument("--lambda-force", type=float, default=0.5)
    ap.add_argument("--lambda-time", type=float, default=1.0)
    ap.add_argument("--no-object-props", action="store_true", help="질량/마찰/크기를 관측에서 제외 (실제 기계 조건)")
    ap.add_argument("--slip-obs", action="store_true", help="미끄러짐 변위를 관측에 추가")
    ap.add_argument("--device", type=str, default="auto")
    add_task_args(ap)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    env_kwargs = dict(num_objects=parse_num_objects(args.num_objects), robot=args.robot, max_force=args.max_force,
                      lambda_force=args.lambda_force, lambda_time=args.lambda_time,
                      observe_object_props=not args.no_object_props, observe_slip=args.slip_obs,
                      **task_kwargs(args))
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    env = make_vec_env(ClawEnv, n_envs=args.n_envs, seed=args.seed, env_kwargs=env_kwargs, vec_env_cls=vec_cls)

    if args.init:
        model = SAC.load(args.init, env=env, device=args.device)
        print(f"loaded {args.init}")
    else:
        model = SAC("MlpPolicy", env, verbose=0, seed=args.seed, device=args.device,
                    learning_rate=3e-4, buffer_size=300_000, learning_starts=2_000,
                    batch_size=256, gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1,
                    ent_coef="auto", policy_kwargs=dict(net_arch=[256, 256]),
                    tensorboard_log=os.path.join(args.out, "tb") if HAS_TB else None)

    callbacks = CallbackList([
        EpisodeCSVLogger(os.path.join(args.out, f"{args.name}_training_rewards.csv")),
        CheckpointCallback(save_freq=max(10_000 // args.n_envs, 1),
                           save_path=os.path.join(args.out, f"{args.name}_checkpoints"), name_prefix=args.name),
    ])
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=args.name,
                reset_num_timesteps=args.init is None)
    path = os.path.join(args.out, args.name)
    model.save(path)
    # 평가/시각화 때 같은 관측 설정으로 환경을 만들 수 있도록 함께 저장
    cfg = {k: v for k, v in env_kwargs.items() if k != "num_objects"}
    with open(path + "_env.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {path}.zip")
    env.close()


if __name__ == "__main__":
    main()
