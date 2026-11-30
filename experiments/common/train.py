"""
experiments/common/train.py
===========================
원본 train_sac.py 와 같은 하이퍼파라미터/커리큘럼으로 ExpClawEnv 에서 SAC 학습.
  1단계: 물체 1개, 30k 스텝 (처음부터)  ->  2단계: 물체 6~10개, 300k 스텝 (1단계 모델에서 이어서)

    python experiments/common/train.py --out experiments/exp1_.../models --name full --seed 0 --obs-mode full
    python experiments/common/train.py ... --name phase --obs-mode phase
    python experiments/common/train.py ... --name full_acc --max-accel 1.5
    python experiments/common/train.py ... --name joint --variable-force
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # experiments/
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # project root

import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from baseline import add_task_args, task_kwargs  # noqa: E402
from common.exp_env import ExpClawEnv  # noqa: E402
from train_sac import EpisodeCSVLogger  # noqa: E402


def make_model(env, seed, device):
    return SAC("MlpPolicy", env, verbose=0, seed=seed, device=device,
               learning_rate=3e-4, buffer_size=300_000, learning_starts=2_000,
               batch_size=256, gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1,
               ent_coef="auto", policy_kwargs=dict(net_arch=[256, 256]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obs-mode", choices=["full", "phase"], default="full")
    ap.add_argument("--max-accel", type=float, default=None)
    ap.add_argument("--stage1-steps", type=int, default=30_000)
    ap.add_argument("--stage2-steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lambda-force", type=float, default=0.5)
    ap.add_argument("--lambda-time", type=float, default=1.0)
    add_task_args(ap)
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)

    cfg = dict(robot="gantry", lambda_force=args.lambda_force, lambda_time=args.lambda_time,
               observe_object_props=False, observe_slip=True, obs_mode=args.obs_mode, max_accel=args.max_accel,
               **task_kwargs(args))
    tag = f"{args.name}_s{args.seed}"
    t_all = time.time()
    model = None
    if os.path.exists(os.path.join(args.out, tag + ".zip")):     # 중단 후 재실행: 끝난 학습은 건너뜀
        print(f"[{tag}] already done -> skip", flush=True)
        return
    for stage, (n_obj, steps) in enumerate([(1, args.stage1_steps), ((6, 10), args.stage2_steps)], 1):
        suffix = "_1obj" if stage == 1 else ""
        if stage == 1 and os.path.exists(os.path.join(args.out, tag + "_1obj.zip")):
            model = SAC.load(os.path.join(args.out, tag + "_1obj.zip"), device=args.device)
            print(f"[{tag}] stage 1 found -> resume from stage 2", flush=True)
            continue
        env = make_vec_env(ExpClawEnv, n_envs=args.n_envs, seed=args.seed + 100 * (stage - 1),
                           env_kwargs=dict(num_objects=n_obj, **cfg), vec_env_cls=SubprocVecEnv)
        if model is None:
            model = make_model(env, args.seed, args.device)
        else:
            model.set_env(env)
        cbs = [EpisodeCSVLogger(os.path.join(args.out, f"{tag}{suffix}_training_rewards.csv"), print_every=50)]
        if stage == 2:
            cbs.append(CheckpointCallback(save_freq=max(100_000 // args.n_envs, 1),
                                          save_path=os.path.join(args.out, f"{tag}_checkpoints"), name_prefix=tag))
        t0 = time.time()
        model.learn(total_timesteps=steps, callback=CallbackList(cbs), reset_num_timesteps=(stage == 1))
        path = os.path.join(args.out, tag + suffix)
        model.save(path)
        with open(path + "_env.json", "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"[{tag}] stage {stage} done in {(time.time() - t0) / 60:.1f} min -> {path}.zip", flush=True)
        env.close()
        if stage == 1:
            # 원본 절차와 동일: 저장 후 다시 불러서 이어 학습 (리플레이 버퍼 초기화)
            model = SAC.load(path + ".zip", device=args.device)
    print(f"[{tag}] total {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
