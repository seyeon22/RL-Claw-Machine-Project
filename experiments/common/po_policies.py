"""
experiments/common/po_policies.py
=================================
불완전 관측 환경(POClawEnv)용 규칙 기반 정책. 모두 Agent 와 같은 '오차 포함 관측' 만 쓴다.

spec = {"kind": "po_rule",
        "F": 6.0,                       고정 집게 힘 [N]
        "speeds": {...},                baseline.schedule_policy 파라미터 (단계별 속도)
        "react": None | {"thresh": m, "v_slow": m/s, "dF": N, "hold": s},
                 운반 중 '측정된 미끄러짐' (관측 지연만큼 집게 속도로 보정) 이 thresh 를 넘으면
                 hold 초 동안 속도 v_slow, 힘 F+dF
        "servo": False | True}          하강 중 '측정된 공 중심' 을 겨냥 (grasp_control 환경에서만 의미 있음)
"""

from __future__ import annotations

import numpy as np

from baseline import schedule_policy  # noqa: E402
from .po_env import PO_IDX


def _encode(env, F, v, adj=(0.0, 0.0)):
    av = 2 * (np.clip(v, env.v_min, env.v_max) - env.v_min) / (env.v_max - env.v_min) - 1
    af = 2 * (np.clip(F, env.f_min, env.f_max) - env.f_min) / (env.f_max - env.f_min) - 1
    n = env.action_space.shape[0]
    if n == 1:
        return np.array([av], dtype=np.float32)
    if n == 2:
        return np.array([af, av], dtype=np.float32)
    return np.array([af, av, *np.clip(np.asarray(adj) / env.grasp_adj_max, -1, 1)], dtype=np.float32)


def po_rule_policy(F=6.0, speeds=None, react=None, servo=False):
    sched = schedule_policy(**(speeds or {}))
    state = {}

    def act(obs, env):
        st = state.setdefault(id(env), {"until": -1.0, "ep_steps": -1})
        if env.steps < st["ep_steps"]:
            st["until"] = -1.0
        st["ep_steps"] = env.steps
        a = sched(obs, env)
        v = env.v_min + (float(a[-1]) + 1) / 2 * (env.v_max - env.v_min)
        f = F
        now = env.steps * env.frame_skip * env.dt
        if react and env.target is not None and env.phase in ("LIFT", "TRANSPORT", "LOWER"):
            o = np.asarray(obs)
            slip = o[PO_IDX["slip"]] / 20.0 + o[PO_IDX["hand_v"]] * env.obs_delay   # 관측 지연 보정
            if np.linalg.norm(slip) > react["thresh"]:
                st["until"] = now + react["hold"]
            if now < st["until"]:
                v = min(v, react["v_slow"])
                f = F + react.get("dF", 0.0)
        adj = (0.0, 0.0)
        if servo and env.target is not None and env.phase == "DESCEND" and env.last_meas is not None:
            adj = env.last_meas[:2] - env.grasp_nominal[:2]
        return _encode(env, f, v, adj)
    return act
