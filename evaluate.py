"""
evaluate.py
===========
학습된 SAC 정책 vs 고정/규칙 기반 Baseline 을 동일한 시드(같은 물체 배치)에서 비교.

    python evaluate.py --model results/sac_push.zip results/sac_sphere.zip --same-task --episodes 30
기준선(고정/규칙 정책)은 첫 번째 모델과 같은 과제(물체 모양, 고정 힘, 배출구 크기)에서 평가한다.
"""

from __future__ import annotations

import argparse
import csv
import os

from stable_baselines3 import SAC

from baseline import (TASK_KEYS, add_task_args, fixed_policy, model_env_config, parse_num_objects, phase_policy,
                      rule_policy, run_episodes, summarize, task_kwargs, tuned_heuristics)
from claw_env import ClawEnv


def sac_policy(model):
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, nargs="*", default=["results/sac_push.zip"],
                    help="비교할 SAC 모델들 (여러 개 가능)")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--num-objects", type=str, default="6-10")
    ap.add_argument("--robot", choices=["gantry", "panda"], default="gantry")
    ap.add_argument("--max-force", type=float, default=None, help="집게 최대 힘 [N] (기본 gantry 10, panda 50)")
    ap.add_argument("--seed", type=int, default=5000, help="학습에 쓰지 않은 시드")
    ap.add_argument("--out", type=str, default=None, help="기본: results/evaluation_<첫 모델 이름>.csv")
    ap.add_argument("--extra-fixed", type=str, nargs="*", default=[], help="추가 고정 정책 'F,v' 목록")
    ap.add_argument("--same-task", action="store_true",
                    help="모든 모델을 첫 번째 모델의 과제(충격 등)에서 평가 (관측 설정은 각 모델 것 유지)")
    add_task_args(ap)   # 모델이 없을 때만 사용
    args = ap.parse_args()

    n_obj = parse_num_objects(args.num_objects)
    models = [m for m in args.model if os.path.exists(m)]
    if models:          # 기준선은 첫 번째 모델의 과제 설정을 따른다
        task = {k: v for k, v in model_env_config(models[0]).items() if k in TASK_KEYS}
    else:
        task = task_kwargs(args)
    task.update(robot=args.robot)
    if args.max_force is not None:
        task["max_force"] = args.max_force
    env = ClawEnv(num_objects=n_obj, **task)
    print(f"task: shape={env.cfg.shape} grip_force={env.grip_force} bin={env.cfg.bin_inner} chute={env.prize_chute} "
          f"push={env.push_prob}/{env.push_accel} offset={env.grasp_offset}")
    envs = {}       # 정책 이름 -> 평가에 쓸 환경 (SAC 모델은 학습 때의 관측 설정을 따름)
    policies = {}
    for mp in args.model:
        if not os.path.exists(mp):
            print(f"[warn] {mp} 없음 -> 건너뜀")
            continue
        cfg = model_env_config(mp)
        if args.same_task:
            cfg = {k: v for k, v in cfg.items() if k not in TASK_KEYS}
            cfg.update(task)
        cfg.update(robot=args.robot)
        if any(cfg.get(k) != task.get(k) for k in TASK_KEYS if k not in ("robot", "max_force")):
            print(f"[warn] {mp} 은 첫 모델과 과제 설정이 다름 -> 기준선과 직접 비교 불가")
        if args.max_force is not None:
            cfg["max_force"] = args.max_force
        tag = "props" if cfg.get("observe_object_props", True) else "no-props"
        if cfg.get("observe_slip"):
            tag += "+slip"
        name = f"SAC {os.path.basename(mp)[:-4]} [{tag}]"
        envs[name] = ClawEnv(num_objects=n_obj, **cfg)
        policies[name] = sac_policy(SAC.load(mp, device="cpu"))
    fmax = env.f_max
    if env.grip_force is not None:      # 힘 고정 과제: 속도만 다른 기준선
        policies.update({f"fixed v={v}": fixed_policy(fmax, v) for v in (1.0, 0.35, 0.2)})
        policies.update({f"phase: empty 1.0 / carry {vc}": phase_policy(1.0, vc) for vc in (0.35, 0.2)})
        policies.update(tuned_heuristics(env))
        policies["oracle rule: speed *"] = rule_policy()
    else:
        policies.update({
            f"fixed F={fmax:.0f} v=1.0 (max)": fixed_policy(fmax, 1.0),
            f"fixed F={0.4 * fmax:.0f} v=0.5": fixed_policy(0.4 * fmax, 0.5),
            f"fixed F={0.2 * fmax:.0f} v=0.3": fixed_policy(0.2 * fmax, 0.3),
            "oracle rule: force+speed *": rule_policy(),
            "oracle rule: force only *": rule_policy(adaptive_speed=False),
        })
    for spec in args.extra_fixed:      # 예: --extra-fixed 13,0.7
        F, v = map(float, spec.split(","))
        policies[f"fixed F={F:g} v={v:g}"] = fixed_policy(F, v)

    results = {}
    for name, pol in policies.items():
        results[name] = summarize(run_episodes(envs.get(name, env), pol, args.episodes, args.seed))
        print(f"evaluated {name}", flush=True)

    hdr = f"{'policy':40s} {'return':>8s} {'success':>8s} {'drops':>6s} {'time[s]':>8s} {'force[N]':>9s}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for name, s in results.items():
        print(f"{name:40s} {s['ret']:8.2f} {s['success_rate']:8.2f} {s['drops']:6.2f} "
              f"{s['sim_time']:8.1f} {s['mean_grip_force']:9.1f}")

    print("* oracle = 숨겨진 질량/마찰 값을 직접 보고 계산하는 규칙 (실제 기계에선 불가능, 참고용 상한)")
    tag = os.path.basename(models[0])[:-4] if models else args.robot
    args.out = args.out or f"results/evaluation_{tag}.csv"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "return", "success_rate", "drops", "sim_time", "mean_grip_force"])
        for name, s in results.items():
            w.writerow([name, s["ret"], s["success_rate"], s["drops"], s["sim_time"], s["mean_grip_force"]])
    print(f"\nsaved -> {args.out}")
    env.close()


if __name__ == "__main__":
    main()
