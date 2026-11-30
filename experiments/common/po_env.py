"""
experiments/common/po_env.py
============================
불완전 관측 (Partial Observability) 실험용 환경. ExpClawEnv 를 확장한다 (원본/기존 실험 코드는 수정하지 않음).

obs_mode
- "full"    : 정확한 전체 상태 (ExpClawEnv full 37차원 + 가속도 제한 시 실제 명령 속도 1) -> SAC-Full (Oracle)
- "partial" : 카메라 + 집게 엔코더 수준의 관측 (프레임 1개 = 32차원 + 실제 명령 속도 1)
      정확한 값 : 집게 위치/속도, 명령 힘, 집게 벌림, 단계 one-hot, 남은 물체 비율, 직전 속도 명령
      오차 포함 : 공 위치 = (obs_delay 초 전의 실제 위치) + N(0, obs_noise^2)  (축마다)
                  -> 공-집게 상대위치, 공->배출구 벡터, 미끄러짐도 이 측정값으로 계산
      제공 안 함: 공 속도, 측정 접촉력, 손가락별 접촉  (대신 '어느 손가락이든 닿았나' 1비트)
  history=k : 최근 k 개 프레임을 이어 붙임 [o_t, o_{t-1}, ..., o_{t-k+1}] (Frame stacking, 에피소드 시작은 첫 프레임 복제)

행동
- 기본 a = [F, v] (집게 힘 1~10N, 속도). 보상은 원본 식 (힘 페널티 λF (F/Fmax)^2 포함)
- fixed_force=F : a = [v] (속도만). 힘은 F 로 고정하지만 힘 페널티는 똑같이 매김 (힘·속도 공동 제어와 리턴 직접 비교용)
- grasp_control=True : a = [F, v, dx, dy]. 하강(DESCEND) 중 집는 목표점을 '기계가 정한 위치(위치 오차 포함)' + (dx, dy)*grasp_adj_max
      로 바꾼다. 다른 단계에서는 dx, dy 를 무시 -> '어디를 잡을지' 를 Agent 가 결정 (3순위 확장)
"""

from __future__ import annotations

from collections import deque

import numpy as np
from gymnasium import spaces

from .exp_env import ExpClawEnv
from claw_env import CARRY_PHASES, PHASES  # noqa: E402  (exp_env 가 sys.path 설정)

PARTIAL_FRAME_DIM = 32


class POClawEnv(ExpClawEnv):
    def __init__(self, obs_mode: str = "partial", history: int = 1, obs_noise: float = 0.005,
                 obs_delay: float = 0.05, fixed_force=None, grasp_control: bool = False,
                 grasp_adj_max: float = 0.03, **kw):
        kw.pop("env", None)
        assert obs_mode in ("full", "partial")
        super().__init__(obs_mode="full", **kw)
        assert self.grip_force is None, "POClawEnv 는 힘 가변 과제 (grip_force=None) 기준"
        assert not (fixed_force is not None and grasp_control)
        self.po = obs_mode == "partial"
        self.history = int(history) if self.po else 1
        self.obs_noise = float(obs_noise)
        self.obs_delay = float(obs_delay)
        self.delay_steps = int(round(self.obs_delay / self.dt))
        self.fixed_force = None if fixed_force is None else float(fixed_force)
        self.grasp_control = bool(grasp_control)
        self.grasp_adj_max = float(grasp_adj_max)
        self.grasp_adj = np.zeros(2)
        self.obs_rng = np.random.default_rng(12345)
        self._pos_buf: deque = deque(maxlen=self.delay_steps + 1)
        self._buf_target = None
        self.rel0_meas = np.zeros(3)
        self.last_meas = None
        if self.po:
            frame = PARTIAL_FRAME_DIM + (1 if self.max_accel is not None else 0)
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(frame * self.history,), dtype=np.float32)
        n_act = 1 if self.fixed_force is not None else (4 if self.grasp_control else 2)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)

    # ------------------------------------------------------------------ gym
    def reset(self, seed=None, options=None):
        if seed is not None:       # 관측 잡음은 별도 RNG: 같은 시드면 물리(물체 배치/충격/위치 오차)는 관측 설정과 무관하게 같다
            self.obs_rng = np.random.default_rng(int(seed) + 987_654_321)
        self._pos_buf.clear()
        self._buf_target = None
        self.grasp_adj = np.zeros(2)
        self.rel0_meas = np.zeros(3)
        self.last_meas = None
        self.grasp_errs = []
        self.grasp_err0s = []
        obs, info = super().reset(seed=seed, options=options)
        if self.po:
            f = self._frame()
            self._hist = deque([f] * self.history, maxlen=self.history)
            obs = self._stacked()
        return obs, info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
        if self.fixed_force is not None:
            af = 2 * (np.clip(self.fixed_force, self.f_min, self.f_max) - self.f_min) / (self.f_max - self.f_min) - 1
            a_base = np.array([af, a[0]])
        else:
            a_base = a[:2]
        if self.grasp_control:
            self.grasp_adj = a[2:4] * self.grasp_adj_max
        obs, r, term, trunc, info = super().step(a_base)
        if self.po:
            self._hist.appendleft(self._frame())
            obs = self._stacked()
        info["force_cost"] = self.lambda_force * (self.last_force / self.f_max) ** 2   # 참고용
        return obs, r, term, trunc, info

    def _stacked(self):
        return np.concatenate(list(self._hist)).astype(np.float32)

    # ------------------------------------------------------------ state machine hooks
    def _set_phase(self, name: str):
        if name == "DESCEND":
            self.grasp_nominal = np.array(self.grasp_pos, dtype=float).copy()
            if self.target is not None:      # 평가 지표: 기계가 정한 집는 위치(위치 오차 포함)와 공 중심의 거리
                self.grasp_err0s.append(float(np.linalg.norm(self.grasp_nominal[:2] - self._obj_pose(self.target)[0][:2])))
        if name == "CLOSE" and self.target is not None:     # 평가 지표: 실제로 잡은 순간 집게 중심 - 공 중심 (수평, 실제 값)
            d = self._obj_pose(self.target)[0][:2] - self.ctrl.grasp_center()[:2]
            self.grasp_errs.append(float(np.linalg.norm(d)))
        if name == "LIFT" and self.po and self.target is not None:
            self.rel0_meas = self._measure() - self.ctrl.grasp_center()   # 미끄러짐 기준점도 측정값으로
        super()._set_phase(name)

    def _substep(self, force, speed, ev):
        if self.grasp_control and self.target is not None and self.phase == "DESCEND":
            self.grasp_pos = self.grasp_nominal + np.array([self.grasp_adj[0], self.grasp_adj[1], 0.0])
        super()._substep(force, speed, ev)
        if self.po:
            self._record_pos()

    # ------------------------------------------------------------------ sensor
    def _record_pos(self):
        if self.target != self._buf_target:
            self._pos_buf.clear()
            self._buf_target = self.target
        if self.target is not None:
            self._pos_buf.append(self._obj_pose(self.target)[0])

    def _measure(self) -> np.ndarray:
        """카메라 측정: obs_delay 전의 실제 위치 + 가우시안 잡음."""
        if self.target != self._buf_target or not self._pos_buf:
            self._pos_buf.clear()
            self._buf_target = self.target
            self._pos_buf.append(self._obj_pose(self.target)[0])
        p_del = self._pos_buf[0]         # maxlen = delay+1 이므로 가득 차면 delay 스텝 전 값
        return p_del + self.obs_rng.normal(0.0, self.obs_noise, 3) if self.obs_noise > 0 else p_del.copy()

    # --------------------------------------------------------------- observation
    def _obs(self) -> np.ndarray:
        if not self.po:
            return super()._obs()
        return np.zeros(self.observation_space.shape, dtype=np.float32)   # reset/step 에서 실제 관측으로 교체

    def _frame(self) -> np.ndarray:
        c = self.ctrl
        hand_p, hand_v = c.hand_pos(), c.hand_vel()
        bin_p = np.array([*self.cfg.bin_center, self.cfg.bin_wall_h])
        oh = np.zeros(len(PHASES))
        slip = np.zeros(3)
        if self.target is None:
            obj_p = rel = d_vec = np.zeros(3)
            contact = 0.0
            self.last_meas = None
        else:
            obj_p = self._measure()
            self.last_meas = obj_p
            rel = np.clip((obj_p - c.grasp_center()) * 10.0, -3, 3)
            cl, cr, _ = c.finger_contacts(self.objects[self.target].body_id)
            contact = float(cl or cr)
            oh[PHASES.index(self.phase)] = 1.0
            d_vec = bin_p - obj_p
            if self.phase in CARRY_PHASES:
                slip = (obj_p - c.grasp_center()) - self.rel0_meas
        slip = np.clip(slip * 20.0, -3, 3)
        remaining = 1.0 - (self.acquired.sum() + self.lost.sum()) / max(1, self.n_obj)
        f_cmd = c.grip_force_cmd / self.f_max
        v_cmd = (self.last_speed - self.v_min) / (self.v_max - self.v_min)
        parts = [hand_p, np.clip(hand_v, -3, 3), obj_p, rel, [f_cmd, contact], d_vec, [np.linalg.norm(d_vec)],
                 oh, [c.opening(), remaining, v_cmd], slip, [np.linalg.norm(slip)]]
        if self.max_accel is not None:
            v_eff = float(np.linalg.norm(getattr(c, "cmd_vel", np.zeros(3))))
            parts.append([(v_eff - self.v_min) / (self.v_max - self.v_min)])
        return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in parts]).astype(np.float32)


# partial 프레임 안의 인덱스 (규칙에서 사용)
#  [hand_p 0:3, hand_v 3:6, obj_p 6:9, rel 9:12, f_cmd 12, contact 13, d_vec 14:17, |d| 17, phase 18:25,
#   opening 25, remaining 26, v_cmd 27, slip 28:31, |slip| 31, (v_eff 32)]
PO_IDX = dict(hand_p=slice(0, 3), hand_v=slice(3, 6), obj_p=slice(6, 9), rel=slice(9, 12), f_cmd=12, contact=13,
              phase=slice(18, 25), slip=slice(28, 31), slip_norm=31)
