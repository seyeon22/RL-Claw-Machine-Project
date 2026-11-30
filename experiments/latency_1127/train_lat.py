"""
experiments/latency_1127/train_lat.py
=====================================
관측 지연이 변하는 과제에서 SAC 학습 (partial_obs_1126/train_po.py 와 같은 하이퍼파라미터/커리큘럼).
환경은 LatencyClawEnv (지연 U(lo, hi), 에피소드/프레임마다, 지연 정보, 위치 예측).

    python train_lat.py --name rd_hard   --history 4 --delay 0 0.2                      # SAC-RandomDelay
    python train_lat.py --name da_hard   --history 4 --delay 0 0.2 --delay-aware        # SAC-DelayAware
    python train_lat.py --name jit_hard  --history 4 --delay 0 0.2 --delay-mode frame   # 프레임마다 지연
    python train_lat.py --name pred_hand --history 1 --delay 0 0.2 --predict hand       # SAC-Predictive

(아래는 원래 train_po.py 설명) 하이퍼파라미터/커리큘럼은 기존 실험과 동일
(물체 1개 30k 스텝 -> 물체 6~10개 300k 스텝, 1단계 모델에서 이어서).

과제 (모든 모델 공통): 공, 운반 중 충격 10~25 m/s^2, 집는 위치 오차 0~3cm, 배출구 16cm,
                      집게 힘 1~10N 가변 + 힘 페널티 λF=0.5, 최대 가속도 a=12 m/s^2

    python train_po.py --name full     --obs-mode full                        # SAC-Full (Oracle)
    python train_po.py --name partial  --obs-mode partial --history 1         # SAC-Partial
    python train_po.py --name history  --obs-mode partial --history 4         # SAC-History
    python train_po.py --name hist_v   --obs-mode partial --history 4 --fixed-force 6   # 속도만 (RQ3)
    python train_po.py --name grasp    --obs-mode partial --history 4 --grasp-control   # 집는 위치까지 (3순위)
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
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from common.latency_env import LatencyClawEnv  # noqa: E402
from common.train import make_model  # noqa: E402
from train_sac import EpisodeCSVLogger  # noqa: E402

from lat_task import LAT_TASK as PO_TASK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obs-mode", choices=["full", "partial"], default="partial")
    ap.add_argument("--history", type=int, default=1)
    ap.add_argument("--obs-noise", type=float, default=PO_TASK["obs_noise"])
    ap.add_argument("--obs-delay", type=float, default=PO_TASK["obs_delay"])
    ap.add_argument("--fixed-force", type=float, default=None)
    ap.add_argument("--grasp-control", action="store_true")
    ap.add_argument("--delay", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--delay-mode", choices=["episode", "frame"], default="episode")
    ap.add_argument("--delay-aware", action="store_true")
    ap.add_argument("--predict", choices=["cv", "hand"], default=None)
    ap.add_argument("--stage1-steps", type=int, default=30_000)
    ap.add_argument("--stage2-steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)

    cfg = dict(PO_TASK, obs_mode=args.obs_mode, history=args.history, obs_noise=args.obs_noise,
               obs_delay=args.obs_delay, fixed_force=args.fixed_force, grasp_control=args.grasp_control,
               delay_range=args.delay, delay_mode=args.delay_mode, delay_aware=args.delay_aware, predict=args.predict)
    cfg.pop("num_objects", None)
    tag = f"{args.name}_s{args.seed}"
    if os.path.exists(os.path.join(args.out, tag + ".zip")):
        print(f"[{tag}] already done -> skip", flush=True)
        return
    t_all = time.time()
    model = None
    for stage, (n_obj, steps) in enumerate([(1, args.stage1_steps), ((6, 10), args.stage2_steps)], 1):
        suffix = "_1obj" if stage == 1 else ""
        if stage == 1 and os.path.exists(os.path.join(args.out, tag + "_1obj.zip")):
            model = SAC.load(os.path.join(args.out, tag + "_1obj.zip"), device=args.device)
            print(f"[{tag}] stage 1 found -> resume from stage 2", flush=True)
            continue
        kw = {k: v for k, v in cfg.items() if k != "env"}
        env = make_vec_env(LatencyClawEnv, n_envs=args.n_envs, seed=args.seed + 100 * (stage - 1),
                           env_kwargs=dict(num_objects=n_obj, **kw), vec_env_cls=SubprocVecEnv)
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
            model = SAC.load(path + ".zip", device=args.device)
    print(f"[{tag}] total {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
