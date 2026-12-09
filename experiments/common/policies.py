"""
experiments/common/policies.py
==============================
평가용 정책을 '스펙(dict)' 으로 정의한다. 스펙은 pickle 가능해서 병렬 worker 안에서 정책을 다시 만든다.

kind
- sac        : {"path": model.zip}
- fixed      : {"v": 0.2}
- phase_rule : {"v_empty": 1.0, "v_carry": 0.2}
- schedule   : {"params": {...}}  baseline.schedule_policy (SAC 를 흉내 낸 단계별 속도 규칙)
- reactive   : {"sched": {...}, "params": {...}}  baseline.reactive_policy
- oracle     : {}  baseline.rule_policy (질량/마찰을 직접 봄, 참고용)
- table      : {"table": {phase: [speed per bin]}, "bin_dt": 0.1}  SAC 의 (단계, 단계 경과 시간)별 평균 속도 재생
- rate       : {"base": spec, "up": dv, "down": dv}  속도 명령 변화량 제한 (m/s per 0.1s 제어 스텝)
- force      : {"base": spec, "F": 6.0}  (힘 가변 과제) 기본 정책의 힘을 F[N] 고정으로 바꿈
"""

from __future__ import annotations

import numpy as np

from . import exp_env  # noqa: F401  (sys.path 설정)
from baseline import (fixed_policy, phase_policy, reactive_policy, rule_policy,  # noqa: E402
                      schedule_policy, to_action)


def _speed_of(env, a) -> float:
    return env.v_min + (float(a[-1]) + 1) / 2 * (env.v_max - env.v_min)


def _with_speed(env, a, v) -> np.ndarray:
    a = np.array(a, dtype=np.float32).copy()
    a[-1] = 2 * (np.clip(v, env.v_min, env.v_max) - env.v_min) / (env.v_max - env.v_min) - 1
    return a


def table_policy(table: dict, bin_dt: float = 0.1):
    tab = {k: np.asarray(v, dtype=float) for k, v in table.items()}

    def act(obs, env):
        ph = env.phase if env.target is not None else "APPROACH"
        arr = tab.get(ph)
        if arr is None or len(arr) == 0:
            v = 0.5
        else:
            v = arr[min(int(env.phase_steps * env.dt / bin_dt), len(arr) - 1)]
        return to_action(env, env.f_max, v)
    return act


def rate_limited(base, up: float, down: float):
    """속도 명령이 제어 스텝(0.1s)당 up 이상 오르거나 down 이상 내려가지 않도록 (부드러운 가감속)."""
    state = {}

    def act(obs, env):
        a = base(obs, env)
        v = _speed_of(env, a)
        if env.steps == 0 or id(env) not in state:
            state[id(env)] = env.v_min
        prev = state[id(env)]
        v = float(np.clip(v, prev - down, prev + up))
        state[id(env)] = v
        return _with_speed(env, a, v)
    return act


def with_force(base, F: float):
    def act(obs, env):
        a = np.array(base(obs, env), dtype=np.float32)
        if env.grip_force is None and a.shape[0] == 2:
            a[0] = 2 * (np.clip(F, env.f_min, env.f_max) - env.f_min) / max(env.f_max - env.f_min, 1e-9) - 1
        return a
    return act


# 원본 37차원 관측의 물체 관련 인덱스 (claw_env._obs 순서)
OBJ_VEL, OBJ_REL, OBJ_CONTACT, OPENING, SLIP = [9, 10, 11], [12, 13, 14], [16, 17, 18], [30], [33, 34, 35, 36]
MASK_GROUPS = {"all": OBJ_VEL + OBJ_REL + OBJ_CONTACT + OPENING + SLIP,
               "velocity": OBJ_VEL,
               "position+slip": OBJ_REL + SLIP}


def masked_sac(spec):
    """개입 실험: 집은 뒤(CLOSE~LOWER) SAC-Full 에 들어가는 물체 상태를 '그 단계의 평균값' 으로 바꿔 넣는다.
    position 을 고정할 땐 물체 절대위치/물체->배출구 벡터도 '집게 위치 + 평균 오프셋' 으로 바꾼다."""
    from stable_baselines3 import SAC
    model = SAC.load(spec["path"], device="cpu")
    means = {k: np.asarray(v) for k, v in spec["means"].items()}
    offs = {k: np.asarray(v) for k, v in spec["pos_offset"].items()}
    idx = MASK_GROUPS[spec["group"]]
    fix_pos = spec["group"] in ("all", "position+slip")

    def act(obs, env):
        ph = env.phase if env.target is not None else "NONE"
        o = np.array(obs, dtype=np.float32)
        if ph in means:
            o[idx] = means[ph][idx]
            if fix_pos:
                objp = o[0:3] + offs[ph]
                d = np.array([*env.cfg.bin_center, env.cfg.bin_wall_h]) - objp
                o[6:9], o[19:22], o[22] = objp, d, np.linalg.norm(d)
        return model.predict(o, deterministic=True)[0]
    return act


def sb3_policy(spec):
    """SAC/TD3/PPO 는 그대로, RecurrentPPO 는 LSTM hidden state 를 에피소드 시작(env.steps==0)마다 초기화한다."""
    algo = spec["algo"]
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(spec["path"], device="cpu")
        mem = {}

        def act(obs, env):
            start = env.steps == 0 or id(env) not in mem
            a, mem[id(env)] = model.predict(obs, state=None if start else mem[id(env)],
                                            episode_start=np.array([start]), deterministic=True)
            return a
        return act
    import stable_baselines3 as sb3
    model = {"sac": sb3.SAC, "td3": sb3.TD3, "ppo": sb3.PPO}[algo].load(spec["path"], device="cpu")
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


def build_policy(spec: dict):
    k = spec["kind"]
    if k == "sac":
        from stable_baselines3 import SAC
        model = SAC.load(spec["path"], device="cpu")
        n = spec.get("obs_dim")      # 관측 앞부분만 사용 (가속도 제한 환경에 기존 모델을 그대로 넣어 볼 때)
        fd = spec.get("freeze_hist")  # 개입 실험: 쌓인 과거 프레임을 현재 프레임 복사본으로 바꿈 (프레임 크기 fd)
        if fd:
            def act(obs, env):
                o = np.asarray(obs, dtype=np.float32)
                return model.predict(np.tile(o[:fd], len(o) // fd), deterministic=True)[0]
            return act
        if n:
            return lambda obs, env: model.predict(obs[:n], deterministic=True)[0]
        return lambda obs, env: model.predict(obs, deterministic=True)[0]
    if k == "sac_masked":
        return masked_sac(spec)
    if k == "fixed":
        v = spec["v"]
        return lambda obs, env: to_action(env, env.f_max, v)
    if k == "phase_rule":
        return phase_policy(spec["v_empty"], spec["v_carry"])
    if k == "schedule":
        return schedule_policy(**spec.get("params", {}))
    if k == "reactive":
        return reactive_policy(schedule_policy(**spec.get("sched", {})), **spec.get("params", {}))
    if k == "oracle":
        return rule_policy()
    if k == "table":
        return table_policy(spec["table"], spec.get("bin_dt", 0.1))
    if k == "rate":
        return rate_limited(build_policy(spec["base"]), spec["up"], spec["down"])
    if k == "force":
        return with_force(build_policy(spec["base"]), spec["F"])
    if k == "sb3":            # 알고리즘 비교 실험 (1203): {"algo": sac|td3|ppo|rppo, "path": model.zip}
        return sb3_policy(spec)
    if k == "po_rule":        # 불완전 관측 실험 (partial_obs_1126)
        from .po_policies import po_rule_policy
        return po_rule_policy(**{x: spec[x] for x in ("F", "speeds", "react", "servo") if x in spec})
    raise ValueError(k)


# 원본 baseline.py 에서 충격+오차 과제용으로 튜닝한 값 (튜닝 시드 200~)
from baseline import REACTIVE_TUNED_PUSH, SCHEDULE_TUNED_PUSH  # noqa: E402

SCHEDULE_TUNED = {"kind": "schedule", "params": dict(SCHEDULE_TUNED_PUSH)}
REACTIVE_TUNED = {"kind": "reactive", "sched": dict(SCHEDULE_TUNED_PUSH), "params": dict(REACTIVE_TUNED_PUSH)}
