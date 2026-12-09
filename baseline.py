from __future__ import annotations

import argparse
from typing import Callable
import numpy as np
from claw_env import CENTER, NC, ClawEnv

Policy = Callable[[np.ndarray, ClawEnv], np.ndarray]

# 상위 규칙 (물체·집기 위치)
HL_RULE_W = dict(block=0.5, above=0.0, cov=1.0, z=0.5, dbin=0.3, fails=0.5, off=0.3, edge=0.0)     # 규칙 A (최종 상위 정책)
HL_RULE_B_W = dict(HL_RULE_W, off=3.0)                                                            # 규칙 B (기하학적 최적 위치)


def _choose_obj(o, score_obj, cand_choice):
    M = o["mask"]
    alive = M.any(1)
    s = np.where(alive, score_obj, -1e9)
    i = int(np.argmax(s))
    return i * NC + int(cand_choice[i])


def rule_hl(w=None, mode="center"):
    w = w or HL_RULE_W

    def cand_cost(o):
        Cd, M = o["cand"], o["mask"]
        cost = Cd[..., 8] + w.get("off", 0.0) * np.abs(Cd[..., :2]).sum(-1) + w.get("edge", 0.0) * np.abs(Cd[..., 2:4]).max(-1)
        if mode == "center":
            cost = np.where(np.arange(NC)[None] == CENTER, cost, 1e9)
        return np.where(M, cost, 1e9)

    def act(o, env=None):
        O = o["obj"]
        cc = cand_cost(o)
        j = cc.argmin(1)
        blk = np.take_along_axis(o["cand"][..., 8], j[:, None], 1)[:, 0]
        s = (-w["block"] * blk - w["above"] * O[:, 12] - w["cov"] * O[:, 13] + w["z"] * O[:, 2] - w["dbin"] * O[:, 14]
             - w["fails"] * O[:, 16])
        return _choose_obj(o, s, j)
    return act


# 하위 규칙 (힘·속도)
LOW_RULE_F = 10.0                    # 최대 힘 (물리를 모르면 세게 잡는 것이 가장 안전)
LOW_RULE_SPEEDS = dict(lift_v0=0.6, lift_v1=1.0, lift_ramp=0.2, trans_v0=1.0, v_transport=1.0, v_lower=1.0, v_descend=1.0,
                       v_empty=1.0)  # 빠른 운반 + 빠른 하강 (튜닝 18개 조합 중 1위)


def encode_action(env, F: float, v: float) -> np.ndarray:
    av = 2 * (np.clip(v, env.v_min, env.v_max) - env.v_min) / (env.v_max - env.v_min) - 1
    af = 2 * (np.clip(F, env.f_min, env.f_max) - env.f_min) / (env.f_max - env.f_min) - 1
    return np.array([af, av], dtype=np.float32)


def low_rule_policy(F: float = LOW_RULE_F, speeds: dict = None) -> Policy:
    sched = schedule_policy(**(speeds or LOW_RULE_SPEEDS))

    def act(obs, env):
        a = sched(obs, env)
        v = env.v_min + (float(a[-1]) + 1) / 2 * (env.v_max - env.v_min)
        return encode_action(env, F, v)
    return act


# 단계별 속도 규칙 (하위 규칙의 바탕)
def to_action(env: ClawEnv, force: float, speed: float) -> np.ndarray:
    av = 2 * (np.clip(speed, env.v_min, env.v_max) - env.v_min) / (env.v_max - env.v_min) - 1
    if env.grip_force is not None:       # 힘 고정 환경: 행동 = [v]
        return np.array([av], dtype=np.float32)
    af = 2 * (np.clip(force, env.f_min, env.f_max) - env.f_min) / max(env.f_max - env.f_min, 1e-9) - 1
    return np.array([af, av], dtype=np.float32)


def schedule_policy(v_empty=1.0, v_descend=0.85, lift_v0=0.08, lift_v1=0.3, lift_ramp=0.4,
                    trans_v0=0.3, v_transport=0.85, trans_ramp=0.4, v_lower=0.9) -> Policy:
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


# 이전 단계 실험 호환용
def fixed_policy(force: float, speed: float) -> Policy:
    return lambda obs, env: to_action(env, force, speed)


def phase_policy(v_empty: float, v_carry: float, force: float = 0.0) -> Policy:
    def act(obs, env: ClawEnv):
        carrying = env.target is not None and env.phase in ("CLOSE", "LIFT", "TRANSPORT", "LOWER")
        return to_action(env, force or env.f_max, v_carry if carrying else v_empty)
    return act


def reactive_policy(base: Policy = None, thresh=0.08, v_slow=0.15, hold=0.8, oracle=False) -> Policy:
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


def rule_policy(speed: float = 0.6, safety: float = 1.4, accel_per_speed: float = 15.0,
                adaptive_speed: bool = True, speeds=(1.0, 0.8, 0.6, 0.45, 0.3, 0.2)) -> Policy:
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


def add_task_args(ap):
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


def main():
    from claw_env import make_env
    ap = argparse.ArgumentParser(description="튜닝한 규칙 (상위 A + 하위 10N/빠른 운반) 으로 몇 판 돌려 보기")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=10000)
    args = ap.parse_args()
    hl = rule_hl()
    for s in range(args.seed, args.seed + args.episodes):
        env = make_env(low_policy=low_rule_policy())
        o, done = env.reset(s), False
        while not done:
            o, r, done, ev = env.step(hl(o, env))
        e = env.low
        print(f"seed {s}: 성공 {int(e.acquired.sum())}/{e.n_obj}  집기 실패 {e.n_miss}  낙하 {e.n_air + e.n_bounce}  "
              f"시도 {len(env.log)}  보상 {e.episode_return():+.0f}  ({env.t():.1f}s)")
        env.close()


if __name__ == "__main__":
    main()
