"""
baseline.py
===========
RL 과 비교할 고정/규칙 기반 제어 정책 + 힘x속도 그리드 스윕 (구현 순서 2번 검증용).

사용 예
    # 힘 x 속도 조합별 성공률/리턴 측정 (2번 검증)
    python baseline.py sweep --episodes 10                        # 현재 과제 (구, 힘 4N 고정): 속도만 스윕
    python baseline.py sweep --variable-force --shape cube --bin-inner 0.26 --no-chute   # 이전 과제

    # 특정 고정 정책 평가
    python baseline.py eval --policy fixed --force 20 --speed 0.5
    python baseline.py eval --policy rule
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Callable, Dict, List

import numpy as np

from claw_env import ClawEnv

Policy = Callable[[np.ndarray, ClawEnv], np.ndarray]


def to_action(env: ClawEnv, force: float, speed: float) -> np.ndarray:
    """물리 단위 (N, m/s) -> [-1, 1] 행동."""
    av = 2 * (np.clip(speed, env.v_min, env.v_max) - env.v_min) / (env.v_max - env.v_min) - 1
    if env.grip_force is not None:       # 힘 고정 환경: 행동 = [v]
        return np.array([av], dtype=np.float32)
    af = 2 * (np.clip(force, env.f_min, env.f_max) - env.f_min) / max(env.f_max - env.f_min, 1e-9) - 1
    return np.array([af, av], dtype=np.float32)


def fixed_policy(force: float, speed: float) -> Policy:
    """항상 같은 힘/속도 (기존 005 코드처럼 고정값)."""
    return lambda obs, env: to_action(env, force, speed)


def phase_policy(v_empty: float, v_carry: float, force: float = 0.0) -> Policy:
    """물체 정보 없이 단계만 보고 속도를 바꾸는 규칙: 빈 집게는 v_empty, 쥐고 있을 땐 v_carry.
    (실제 기계에서도 가능한 현실적인 기준선)"""
    def act(obs, env: ClawEnv):
        carrying = env.target is not None and env.phase in ("CLOSE", "LIFT", "TRANSPORT", "LOWER")
        return to_action(env, force or env.f_max, v_carry if carrying else v_empty)
    return act


def schedule_policy(v_empty=1.0, v_descend=0.85, lift_v0=0.08, lift_v1=0.3, lift_ramp=0.4,
                    trans_v0=0.3, v_transport=0.85, trans_ramp=0.4, v_lower=0.9) -> Policy:
    """SAC 가 배운 전략을 흉내 낸 단계별 속도 규칙 (Phase-aware heuristic).
    기본값 = 충격 없는 공 과제에서 격자 탐색(54개 조합, 튜닝 시드 200~205)으로 고른 값.
    - 빈 집게 이동/하강은 빠르게
    - CLOSE 부터 lift_v0 (CLOSE->LIFT 전환이 제어 스텝 중간에 일어나므로, 미리 느리게 해 둬야 함)
    - LIFT: lift_v0 -> lift_v1 로 lift_ramp 초 동안 가속,  TRANSPORT: trans_v0 -> v_transport 로 trans_ramp 초 동안 가속"""
    def ramp(env, a, b, T):
        return a + (b - a) * min(1.0, env.phase_steps * env.dt / max(T, 1e-6))

    def act(obs, env: ClawEnv):
        ph = env.phase if env.target is not None else "APPROACH"
        if ph == "CLOSE":
            v = lift_v0
        elif ph == "LIFT":
            v = ramp(env, lift_v0, lift_v1, lift_ramp)
        elif ph == "TRANSPORT":
            v = ramp(env, trans_v0, v_transport, trans_ramp)
        else:
            v = {"APPROACH": v_empty, "DESCEND": v_descend, "LOWER": v_lower}.get(ph, v_empty)
        return to_action(env, env.f_max, v)
    return act


def reactive_policy(base: Policy = None, thresh=0.08, v_slow=0.15, hold=0.8, oracle=False) -> Policy:
    """단계별 규칙 + 흔들림 반응: 운반 중 공이 집게에 대해 움직이면(상대 속도 > thresh m/s) hold 초 동안 v_slow.
    관측 가능한 값(공 속도 - 집게 속도)만 쓴다. oracle=True 는 보정 실험용 (충격 발생 사실을 직접 앎)."""
    base = base or schedule_policy()
    state = {}

    def act(obs, env: ClawEnv):
        st = state.setdefault(id(env), {"until": -1.0, "ep_steps": -1})
        if env.steps < st["ep_steps"]:          # 새 에피소드
            st["until"] = -1.0
        st["ep_steps"] = env.steps
        now = env.steps * env.frame_skip * env.dt
        if env.target is not None and env.phase in ("LIFT", "TRANSPORT", "LOWER"):
            if oracle:
                hit = env.push_active or any(t0 <= env.carry_steps < t1 + 24 for t0, t1, _ in env.pushes)
            else:
                v_obj = np.array(env.pb.getBaseVelocity(env.objects[env.target].body_id)[0])
                hit = np.linalg.norm(v_obj - env.ctrl.hand_vel()) > thresh
            if hit:
                st["until"] = now + hold
            if now < st["until"]:
                return to_action(env, env.f_max, v_slow)
        return base(obs, env)
    return act


# 격자 탐색으로 고른 규칙 파라미터 (튜닝 시드 200~, 평가 시드 5000~ 와 분리)
SCHEDULE_TUNED_PUSH = dict(lift_v0=0.25, lift_v1=0.5, lift_ramp=0.4, trans_v0=0.5, v_transport=0.6)   # 충격+오차 과제
REACTIVE_TUNED_PUSH = dict(thresh=0.3, v_slow=0.3, hold=0.3)


def tuned_heuristics(env: ClawEnv) -> Dict[str, Policy]:
    """과제에 맞게 튜닝한 단계별 속도 규칙들 (공정한 비교용 기준선)."""
    disturbed = env.push_prob > 0 or env.grasp_offset > 0
    sched = SCHEDULE_TUNED_PUSH if disturbed else {}
    out = {"schedule rule (SAC-like, tuned)": schedule_policy(**sched)}
    if disturbed:
        out["reactive rule (slow on shake, tuned)"] = reactive_policy(schedule_policy(**sched), **REACTIVE_TUNED_PUSH)
    return out


def rule_policy(speed: float = 0.6, safety: float = 1.4, accel_per_speed: float = 15.0,
                adaptive_speed: bool = True, speeds=(1.0, 0.8, 0.6, 0.45, 0.3, 0.2)) -> Policy:
    """물체의 질량/마찰을 알고 있다고 가정한 규칙 기반 제어 (사람이 짠 휴리스틱).
    손가락 n 개 마찰로 버티려면  n*mu*F >= m*(g + a),  a ~= accel_per_speed * v  (실측 근사).
    adaptive_speed=True : 운반 중엔 필요한 힘이 Fmax 안에 들어오는 가장 빠른 속도를 고르고,
                          빈 집게로 이동할 땐 최고 속도.  False : 항상 speed 로 고정, 힘만 조절."""
    def need(o, v, env):
        return safety * o.mass * (10.0 + accel_per_speed * v) / (env.ctrl.n_fingers * o.friction)

    def act(obs, env: ClawEnv):
        if env.target is None:
            return to_action(env, env.f_min, speed)
        o = env.objects[env.target]
        if not adaptive_speed:
            return to_action(env, need(o, speed, env), speed)
        carrying = env.phase in ("CLOSE", "LIFT", "TRANSPORT", "LOWER")
        if not carrying:
            return to_action(env, env.f_min, speeds[0])
        for v in speeds:
            if need(o, v, env) <= env.f_max:
                return to_action(env, need(o, v, env), v)
        return to_action(env, env.f_max, speeds[-1])
    return act


def run_episodes(env: ClawEnv, policy: Policy, episodes: int, seed0: int = 1000) -> List[Dict]:
    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        ret, steps = 0.0, 0
        while True:
            obs, r, term, trunc, info = env.step(policy(obs, env))
            ret += r
            steps += 1
            if term or trunc:
                break
        rows.append(dict(seed=seed0 + ep, ret=ret, steps=steps, success_rate=info["success_rate"],
                         acquired=info["acquired"], n_objects=info["n_objects"], drops=info["drops"],
                         sim_time=info["sim_time"], mean_grip_force=info["mean_grip_force"]))
    return rows


def summarize(rows: List[Dict]) -> Dict:
    keys = ["ret", "success_rate", "drops", "sim_time", "mean_grip_force"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def model_env_config(model_path: str) -> dict:
    """train_sac.py 가 모델 옆에 저장한 <name>_env.json 을 읽는다 (관측 설정 등).
    파일이 없는 예전 모델은 질량/마찰/크기를 관측하던 기본 설정으로 간주."""
    import json
    path = model_path[:-4] if model_path.endswith(".zip") else model_path
    try:
        with open(path + "_env.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return dict(observe_object_props=True, observe_slip=False)


TASK_KEYS = ("robot", "max_force", "grip_force", "object_shape", "bin_inner", "prize_chute",
             "push_prob", "push_accel", "grasp_offset")


def add_task_args(ap):
    """과제(환경 물리) 설정 CLI. 기본값 = 현재 과제: 구, 집게 힘 4N 고정, 배출구 16cm, 운반 중 충격, 집는 위치 오차."""
    ap.add_argument("--grip-force", type=float, default=4.0, help="고정 집게 힘 [N] (RL 은 속도만 결정)")
    ap.add_argument("--variable-force", action="store_true", help="힘도 RL 이 결정 (이전 과제, 범위 1~--max-force)")
    ap.add_argument("--shape", choices=["sphere", "cube", "mixed"], default="sphere", help="물체 모양")
    ap.add_argument("--bin-inner", type=float, default=0.16, help="배출구(획득 구역) 안쪽 한 변 [m]")
    ap.add_argument("--no-chute", action="store_true", help="획득한 물체를 치우지 않고 상자에 쌓음")
    ap.add_argument("--push-prob", type=float, default=0.5, help="운반 중 충격 확률 (물체당 2번 시도, 0 = 없음)")
    ap.add_argument("--push-accel", type=float, nargs=2, default=[10.0, 25.0], help="충격 크기 범위 [m/s^2]")
    ap.add_argument("--grasp-offset", type=float, default=0.03, help="집는 위치 오차 최대값 [m] (0 = 항상 중심)")


def task_kwargs(args) -> dict:
    return dict(grip_force=None if args.variable_force else args.grip_force, object_shape=args.shape,
                bin_inner=args.bin_inner, prize_chute=not args.no_chute,
                push_prob=args.push_prob, push_accel=tuple(args.push_accel), grasp_offset=args.grasp_offset)


def parse_num_objects(s: str):
    if "-" in s:
        a, b = s.split("-")
        return (int(a), int(b))
    return int(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "eval"])
    ap.add_argument("--policy", choices=["fixed", "rule"], default="fixed")
    ap.add_argument("--force", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--num-objects", type=str, default="6-10")
    ap.add_argument("--robot", choices=["gantry", "panda"], default="gantry")
    ap.add_argument("--max-force", type=float, default=None, help="집게 최대 힘 [N] (기본 gantry 10, panda 50)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", type=str, default="results")
    add_task_args(ap)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    env = ClawEnv(num_objects=parse_num_objects(args.num_objects), robot=args.robot, max_force=args.max_force,
                  **task_kwargs(args))

    if args.mode == "eval":
        pol = fixed_policy(args.force, args.speed) if args.policy == "fixed" else rule_policy(args.speed)
        s = summarize(run_episodes(env, pol, args.episodes, args.seed))
        print(f"[{args.policy}] " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))
        return

    if env.grip_force is not None:      # 힘 고정 과제: 속도만 스윕
        forces = [env.grip_force]
    else:
        forces = [1.5, 2, 3, 4, 5, 6, 8, 10] if args.robot == "gantry" else [3, 6, 10, 15, 20, 30, 40, 50]
    speeds = [0.1, 0.3, 0.5, 0.7, 1.0]
    path = os.path.join(args.out, f"baseline_sweep_{args.robot}.csv")
    table = np.zeros((len(forces), len(speeds)))
    rets = np.zeros_like(table)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["force", "speed", "ret", "success_rate", "drops", "sim_time", "mean_grip_force"])
        w.writeheader()
        for i, F in enumerate(forces):
            for j, v in enumerate(speeds):
                s = summarize(run_episodes(env, fixed_policy(F, v), args.episodes, args.seed))
                w.writerow(dict(force=F, speed=v, **s))
                table[i, j], rets[i, j] = s["success_rate"], s["ret"]
                print(f"F={F:5.1f}N v={v:.2f}m/s  success={s['success_rate']:.2f}  ret={s['ret']:7.1f}  "
                      f"drops={s['drops']:.2f}  time={s['sim_time']:.1f}s", flush=True)
    print("\n성공률 (행: 힘 N, 열: 속도 m/s)")
    print("        " + "".join(f"{v:>7.1f}" for v in speeds))
    for i, F in enumerate(forces):
        print(f"{F:6.1f}  " + "".join(f"{x:7.2f}" for x in table[i]))
    print("\n평균 리턴")
    print("        " + "".join(f"{v:>7.1f}" for v in speeds))
    for i, F in enumerate(forces):
        print(f"{F:6.1f}  " + "".join(f"{x:7.1f}" for x in rets[i]))
    rule = summarize(run_episodes(env, rule_policy(), args.episodes, args.seed))
    print("\n[rule-based] " + "  ".join(f"{k}={v:.3f}" for k, v in rule.items()))
    print(f"saved -> {path}")
    env.close()


if __name__ == "__main__":
    main()
