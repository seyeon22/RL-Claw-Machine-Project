"""
experiments/common/latency_env.py
=================================
관측 지연이 변하는 환경 (latency_1127 실험). POClawEnv 를 확장한다 (기존 코드/결과는 그대로).

추가 옵션 (모두 obs_mode="partial" 에서만 의미 있음)
- delay_range=(lo, hi) [s] : 관측 지연을 U(lo, hi) 에서 뽑는다. None 이면 obs_delay 고정 (= POClawEnv 와 같은 동작)
- delay_mode : "episode" -> 에피소드마다 한 번 뽑음 / "frame" -> 관측(프레임)마다 따로 뽑음 (jitter)
      지연은 별도 RNG (시드 + 555,555) 로 뽑는다 -> 같은 시드면 정책과 상관없이 지연 순서가 같다 (짝 비교 가능)
- delay_aware : 각 프레임 끝에 '이 관측의 지연 / 0.2s' 1차원 추가 (지연을 안다고 가정, SAC-DelayAware)
- predict : None | "cv" | "hand"   지연된 위치 대신 '현재 위치 예측값' 을 관측으로 준다 (지연값은 안다고 가정)
      cv   : p_hat = p_{t-d} + v_hat * d,  v_hat = 최근 두 측정의 차분 / 두 측정 시각 차   (등속도 가정)
      hand : p_hat = p_{t-d} + (g_t - g_{t-d})  (운반 단계에서만. g = 집게 중심, 엔코더라 정확)
             -> '공은 집게와 같이 움직인다' 는 가정. 그 외 단계(공이 바닥에 있음)는 측정값 그대로
- fake_lag [s] : 진단용. 지연 0 의 '현재' 위치에서 실제 공 속도 x fake_lag 만큼 뒤로 뺀 값을 준다
      (1차 지연 근사: 오래된 정보는 없고, '집게가 움직이면 공이 뒤처져 보이는' 효과만 재현)

시간 기준: 측정은 시뮬레이션 서브스텝(1/240s)마다 버퍼에 쌓고, 지연 d 는 round(d / dt) 서브스텝 전 값을 쓴다.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from gymnasium import spaces

from .po_env import PARTIAL_FRAME_DIM, POClawEnv
from claw_env import CARRY_PHASES  # noqa: E402

AWARE_SCALE = 0.2


class LatencyClawEnv(POClawEnv):
    def __init__(self, delay_range=None, delay_mode: str = "episode", delay_aware: bool = False,
                 predict=None, fake_lag: float = 0.0, **kw):
        kw.pop("env", None)
        super().__init__(**kw)
        assert delay_mode in ("episode", "frame")
        assert predict in (None, "cv", "hand")
        self.delay_range = None if delay_range is None else (float(delay_range[0]), float(delay_range[1]))
        self.delay_mode = delay_mode
        self.delay_aware = bool(delay_aware) and self.po
        self.predict = predict
        self.fake_lag = float(fake_lag)
        hi = self.delay_range[1] if self.delay_range else self.obs_delay
        self.max_delay_steps = int(round(hi / self.dt))
        self.nominal_delay = self.obs_delay
        self.delay_rng = np.random.default_rng(54321)
        self._buf: deque = deque(maxlen=self.max_delay_steps + 1)   # (obj_pos, grasp_center)
        self._prev_meas = None       # cv 예측용 (측정 위치, 측정 시각[서브스텝])
        self._v_hat = np.zeros(3)
        self.cur_delay_steps = self.delay_steps
        self.delay_log = []
        if self.po:
            frame = PARTIAL_FRAME_DIM + (1 if self.max_accel is not None else 0) + (1 if self.delay_aware else 0)
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(frame * self.history,), dtype=np.float32)

    # ------------------------------------------------------------------ gym
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.delay_rng = np.random.default_rng(int(seed) + 555_555)
        self._buf.clear()
        self._prev_meas = None
        self._v_hat = np.zeros(3)
        self.delay_log = []
        self._draw_delay()
        return super().reset(seed=seed, options=options)

    def _draw_delay(self):
        if self.delay_range is None:
            d = self.nominal_delay
        else:
            d = float(self.delay_rng.uniform(*self.delay_range))
        self.cur_delay_steps = int(round(d / self.dt))
        self.obs_delay = self.cur_delay_steps * self.dt    # 규칙(반응형)의 지연 보정도 실제 지연을 쓴다
        self.delay_steps = self.cur_delay_steps

    # ------------------------------------------------------------------ sensor
    def _record_pos(self):
        if self.target != self._buf_target:
            self._buf.clear()
            self._buf_target = self.target
            self._prev_meas = None
            self._v_hat = np.zeros(3)
        if self.target is not None:
            self._buf.append((self._obj_pose(self.target)[0], self.ctrl.grasp_center().copy()))

    def _delayed(self):
        """-> (지연된 실제 위치, 그 시각의 집게 중심, 실제 쓴 지연 서브스텝 수)"""
        if self.target != self._buf_target or not self._buf:
            self._buf.clear()
            self._buf_target = self.target
            self._prev_meas = None
            self._v_hat = np.zeros(3)
            self._buf.append((self._obj_pose(self.target)[0], self.ctrl.grasp_center().copy()))
        k = min(self.cur_delay_steps, len(self._buf) - 1)    # 목표가 바뀐 직후엔 버퍼가 짧다 (가장 오래된 값)
        p, g = self._buf[-1 - k]
        return np.asarray(p, dtype=float), np.asarray(g, dtype=float), k

    def _noise(self):
        return self.obs_rng.normal(0.0, self.obs_noise, 3) if self.obs_noise > 0 else np.zeros(3)

    def _measure(self, update_state=None) -> np.ndarray:
        if update_state is None:     # POClawEnv 는 인자 없이 부른다 -> cv 상태는 프레임을 만들 때만 갱신
            update_state = getattr(self, "_in_frame", False)
        if self.fake_lag > 0:
            p_now = np.asarray(self._obj_pose(self.target)[0], dtype=float)
            v_obj = np.array(self.pb.getBaseVelocity(self.objects[self.target].body_id)[0])
            return p_now - v_obj * self.fake_lag + self._noise()
        p_del, g_del, k = self._delayed()
        z = p_del + self._noise()
        if self.predict is None:
            return z
        d = k * self.dt
        if self.predict == "hand":
            if self.phase in CARRY_PHASES:
                return z + (self.ctrl.grasp_center() - g_del)
            return z
        # cv: 최근 두 측정 (같은 목표) 의 차분으로 속도 추정
        t_cap = self.sim_steps - k
        v = self._v_hat
        if update_state:
            if self._prev_meas is not None:
                zp, tp = self._prev_meas
                dt_cap = (t_cap - tp) * self.dt
                if dt_cap >= 0.025:
                    v = np.clip((z - zp) / dt_cap, -2.0, 2.0)
                    self._v_hat = v
            self._prev_meas = (z, t_cap)
        return z + v * d

    def _frame(self) -> np.ndarray:
        if self.delay_mode == "frame" and self.delay_range is not None:
            self._draw_delay()
        if self.target is not None:
            self.delay_log.append(self.cur_delay_steps * self.dt)
        # POClawEnv._frame 은 self._measure() 를 한 번 부른다 -> cv 상태 갱신은 이 호출에서만
        self._in_frame = True
        try:
            f = super()._frame()
        finally:
            self._in_frame = False
        if self.delay_aware:
            f = np.concatenate([f, [self.cur_delay_steps * self.dt / AWARE_SCALE]]).astype(np.float32)
        return f
