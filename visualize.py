"""
visualize.py
============
PyBullet GUI 로 인형뽑기 시뮬레이션 보기.

    python visualize.py --model results/sac_push.zip                  # 현재 과제: 공, 힘 4N 고정, 운반 중 충격 + 집는 위치 오차
    python visualize.py --policy schedule                             # 비교: 튜닝한 단계별 속도 규칙
    python visualize.py --model results/sac_sphere.zip                # 이전 과제: 충격 없음
    python visualize.py --policy fixed --speed 1.0                    # 항상 최고 속도 -> 낙하 관찰
    python visualize.py --policy phase --speed 0.35                   # 빈 집게 1.0 / 운반 0.35
    python visualize.py --model results/sac_gantry_real.zip           # 이전 과제: 큐브, 힘+속도를 SAC 가 결정
    python visualize.py --robot panda --model results/sac_claw.zip    # 이전 Panda 로봇팔 버전
"""

from __future__ import annotations

import argparse

from baseline import (add_task_args, fixed_policy, model_env_config, parse_num_objects, phase_policy, rule_policy,
                      task_kwargs, tuned_heuristics)
from claw_env import ClawEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--policy", choices=["fixed", "phase", "schedule", "reactive", "rule"], default="schedule",
                    help="모델이 없을 때: fixed(속도 고정), phase(빈 집게 1.0 / 운반 --speed), "
                         "schedule(SAC 모방 단계별 규칙), reactive(흔들리면 감속), rule(질량을 아는 oracle)")
    ap.add_argument("--force", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--num-objects", type=str, default="6-10")
    ap.add_argument("--robot", choices=["gantry", "panda"], default="gantry")
    ap.add_argument("--max-force", type=float, default=None, help="집게 최대 힘 [N] (기본 gantry 10, panda 50)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fast", action="store_true", help="실시간 sleep 없이 실행")
    add_task_args(ap)   # 모델이 없을 때만 사용 (모델은 학습 때 설정을 따름)
    args = ap.parse_args()

    cfg = model_env_config(args.model) if args.model else task_kwargs(args)
    cfg.update(robot=args.robot)
    if args.max_force is not None:
        cfg["max_force"] = args.max_force
    env = ClawEnv(num_objects=parse_num_objects(args.num_objects), render_mode="human", realtime=not args.fast, **cfg)
    if args.model:
        from stable_baselines3 import SAC
        model = SAC.load(args.model, device="cpu")
        policy = lambda obs, e: model.predict(obs, deterministic=True)[0]
        label = f"SAC ({args.model})"
    elif args.policy == "fixed":
        policy = fixed_policy(args.force, args.speed)
        label = f"fixed v={args.speed}"
    elif args.policy == "phase":
        policy = phase_policy(1.0, args.speed, args.force)
        label = f"phase empty 1.0 / carry {args.speed}"
    elif args.policy in ("schedule", "reactive"):
        h = tuned_heuristics(env)
        name = [k for k in h if k.startswith(args.policy)][0] if any(k.startswith(args.policy) for k in h) else list(h)[0]
        policy, label = h[name], name
    else:
        policy = rule_policy()
        label = "oracle rule"

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        ret = 0.0
        while True:
            obs, r, term, trunc, info = env.step(policy(obs, env))
            ret += r
            if term or trunc:
                break
        print(f"[{label}] ep {ep}: return={ret:.1f}  acquired {info['acquired']}/{info['n_objects']}  "
              f"drops={info['drops']}  time={info['sim_time']:.1f}s  mean force={info['mean_grip_force']:.1f}N")
    input("Enter 를 누르면 종료합니다...")
    env.close()


if __name__ == "__main__":
    main()
