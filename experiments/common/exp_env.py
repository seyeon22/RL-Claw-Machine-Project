"""
experiments/common/exp_env.py
=============================
실험용 ClawEnv 확장 (원본 claw_env.py 는 수정하지 않음).

추가 옵션
- obs_mode="full"  : 원본 관측 그대로 (sac_push 와 같은 37차원: 33 + 미끄러짐 4)
  obs_mode="phase" : 물체 정보 없이 '이동 단계 + 진행률' 만 보는 최소 관측 (13차원)
      [단계 one-hot(7), 구간 진행률, 구간 남은 거리, 단계 경과 시간, 운반 경과 시간, 직전 속도 명령, 남은 물체 비율]
      -> 물체 위치/속도, 공-집게 상대위치, 접촉/접촉력, 미끄러짐, 집게 벌림, 물체->배출구 벡터는 없음
- max_accel [m/s^2] : 집게 명령점의 최대 가속도. 속도 명령이 바뀌어도 이 가속도로 점진적으로 따라간다.
      waypoint 에 도착할 때도 이 가속도로 감속한다 (사다리꼴 속도). 관측에 '현재 실제 명령 속도' 1차원 추가.
- push_mode="time"     : 원본 방식 (운반 시작 후 0.1~2.5초 사이 시각, 2번 시도 x 확률 push_prob)
  push_mode="progress" : 노출 통제 방식. 운반 경로(LIFT+TRANSPORT) 진행률이 u~U(push_progress) 를 지날 때
                         충격. push_count 번 시도 x 확률 push_prob. 속도와 무관하게 운반 1회당 충격 횟수가 같다.
- 충격 통계: carries(운반 시작 횟수), pushes(실제 충격 수), shock_drops(충격 후 1초 안에 떨어뜨린 횟수)
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pybullet as p
from gymnasium import spaces

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)   # claw_controller 의 URDF 경로가 프로젝트 루트 기준 상대경로라서

from claw_controller import GantryClaw  # noqa: E402
from claw_env import CARRY_PHASES, PHASES, ClawEnv  # noqa: E402

PHASE_OBS_DIM = 13


class AccelLimitedGantry(GantryClaw):
    """명령점 속도 벡터의 변화율을 max_accel 로 제한한 갠트리 (ClawEnv 가 만든 객체의 __class__ 를 교체해 사용)."""

    max_accel = 2.0

    def reset_to(self, home_pos):
        super().reset_to(home_pos)
        self.cmd_vel = np.zeros(3)

    def move_step(self, waypoint, yaw, speed, tol=0.01) -> bool:
        wp = np.asarray(waypoint, dtype=float)
        if not hasattr(self, "cmd_vel"):
            self.cmd_vel = np.zeros(3)
        a, dt = self.max_accel, self.dt
        d = wp - self.cmd_pos
        dist = float(np.linalg.norm(d))
        if dist > 1e-9:
            # 남은 거리에서 a 로 멈출 수 있는 속도 이하로 (도착 시 감속)
            v_des = d / dist * min(max(speed, 0.0), math.sqrt(2.0 * a * dist))
        else:
            v_des = np.zeros(3)
        dv = v_des - self.cmd_vel
        n = float(np.linalg.norm(dv))
        if n > a * dt:
            dv *= a * dt / n
        self.cmd_vel = self.cmd_vel + dv
        step = self.cmd_vel * dt
        arrived = dist <= max(float(np.dot(step, d / dist)) if dist > 1e-9 else 0.0, 1e-4)
        if arrived:
            self.cmd_pos = wp.copy()
            self.cmd_vel = np.zeros(3)
        else:
            self.cmd_pos = self.cmd_pos + step
        self.cmd_at_target = arrived
        self.cmd_yaw = float(yaw)
        self._joint_targets(self.cmd_pos, self.cmd_yaw)
        return arrived and np.linalg.norm(self.hand_pos() - wp) < tol


class ExpClawEnv(ClawEnv):
    def __init__(self, obs_mode: str = "full", max_accel=None, push_mode: str = "time", push_count: int = 2,
                 push_progress=(0.15, 0.85), shock_window: float = 1.0, **kw):
        super().__init__(**kw)
        assert obs_mode in ("full", "phase")
        assert push_mode in ("time", "progress")
        self.obs_mode = obs_mode
        self.max_accel = max_accel
        self.push_mode = push_mode
        self.push_count = int(push_count)
        self.push_progress = tuple(push_progress)
        self.shock_window = shock_window
        if max_accel is not None:
            assert self.robot == "gantry", "max_accel 은 gantry 만 지원"
            self.ctrl.__class__ = AccelLimitedGantry
            self.ctrl.max_accel = float(max_accel)
            self.ctrl.cmd_vel = np.zeros(3)
        base = PHASE_OBS_DIM if obs_mode == "phase" else self.observation_space.shape[0]
        dim = base + (1 if max_accel is not None else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(dim,), dtype=np.float32)
        self.seg_len = 0.0
        self.sim_steps = 0

    # ------------------------------------------------------------------ gym
    def reset(self, seed=None, options=None):
        self.sim_steps = 0
        self.last_push_step = None
        self.seg_len = 0.0
        obs, info = super().reset(seed=seed, options=options)
        self.stats.update(carries=0, shock_drops=0)
        return self._obs(), self._info()

    def _info(self):
        info = super()._info()
        info.update(carries=self.stats.get("carries", 0), shock_drops=self.stats.get("shock_drops", 0))
        return info

    # ------------------------------------------------------------ state machine hooks
    def _current_waypoint(self):
        if self.target is None:
            return None
        ph = self.phase
        if ph == "APPROACH":
            pos, _ = self._obj_pose(self.target)
            return np.array([pos[0], pos[1], self.travel_z])
        if ph == "DESCEND":
            return np.asarray(self.grasp_pos)
        if ph == "LIFT":
            return np.array([self.grasp_pos[0], self.grasp_pos[1], self.travel_z])
        if ph == "TRANSPORT":
            return np.array([self.drop_xy[0], self.drop_xy[1], self.travel_z])
        if ph == "LOWER":
            return np.array([self.drop_xy[0], self.drop_xy[1], self.release_z])
        return None

    def _set_phase(self, name: str):
        super()._set_phase(name)
        try:
            wp = self._current_waypoint()
        except AttributeError:
            wp = None
        self.seg_len = float(np.linalg.norm(wp - self.ctrl.cmd_pos)) if wp is not None else 0.0

    def _substep(self, force, speed, ev):
        self.sim_steps += 1
        super()._substep(force, speed, ev)

    def _fail_current(self, ev, count_drop: bool):
        if count_drop and self.last_push_step is not None \
                and (self.sim_steps - self.last_push_step) * self.dt <= self.shock_window:
            self.stats["shock_drops"] += 1
        super()._fail_current(ev, count_drop)

    # ------------------------------------------------------------------ pushes
    def _schedule_pushes(self):
        self.stats["carries"] = self.stats.get("carries", 0) + 1
        self.last_push_step = None
        if self.push_mode == "time":
            return super()._schedule_pushes()
        # 노출 통제: 운반 경로 진행률 기준
        self.carry_steps = 0
        self.pushes = []
        c = self.ctrl
        lift = abs(self.travel_z - c.cmd_pos[2])
        horiz = float(np.hypot(self.drop_xy[0] - self.grasp_pos[0], self.drop_xy[1] - self.grasp_pos[1]))
        self.carry_total = max(lift + horiz, 1e-6)
        self.carry_travel = 0.0
        self._prev_cmd = c.cmd_pos.copy()
        for _ in range(self.push_count):
            if self.np_random.random() < self.push_prob:
                u = self.np_random.uniform(*self.push_progress)
                mag = self.np_random.uniform(*self.push_accel) * self.objects[self.target].mass
                th = self.np_random.uniform(0, 2 * math.pi)
                d = np.array([math.cos(th), math.sin(th), self.np_random.uniform(-0.5, 0.5)])
                self.pushes.append(dict(u=u, f=mag * d / np.linalg.norm(d), start=None))

    def _apply_push(self):
        if self.push_mode == "time":
            n0 = self.stats["pushes"]
            super()._apply_push()
            if self.stats["pushes"] > n0:
                self.last_push_step = self.sim_steps
            return
        self.push_active = False
        if self.target is None or self.phase not in CARRY_PHASES:
            return
        self.carry_steps += 1
        c = self.ctrl
        if self.phase in ("LIFT", "TRANSPORT"):
            self.carry_travel += float(np.linalg.norm(c.cmd_pos - self._prev_cmd))
        self._prev_cmd = c.cmd_pos.copy()
        prog = self.carry_travel / self.carry_total
        n_dur = max(1, int(round(self.push_duration / self.dt)))
        for pu in self.pushes:
            if pu["start"] is None and prog >= pu["u"]:
                pu["start"] = self.carry_steps
                self.stats["pushes"] += 1
                self.last_push_step = self.sim_steps
            if pu["start"] is not None and self.carry_steps < pu["start"] + n_dur:
                self.push_active = True
                self.pb.applyExternalForce(self.objects[self.target].body_id, -1, pu["f"].tolist(),
                                           self._obj_pose(self.target)[0].tolist(), p.WORLD_FRAME)

    # --------------------------------------------------------------- observation
    def _phase_obs(self) -> np.ndarray:
        oh = np.zeros(len(PHASES))
        if self.target is None:
            return np.zeros(PHASE_OBS_DIM)
        oh[PHASES.index(self.phase)] = 1.0
        wp = self._current_waypoint()
        if wp is not None:
            rem = float(np.linalg.norm(wp - self.ctrl.cmd_pos))
            prog = 1.0 - rem / self.seg_len if self.seg_len > 1e-6 else 1.0
        else:
            rem = 0.0
            prog = min(1.0, self.phase_steps / (96.0 if self.phase == "CLOSE" else 60.0))
        t_phase = self.phase_steps * self.dt
        t_carry = self.carry_steps * self.dt if self.phase in CARRY_PHASES else 0.0
        v_cmd = (self.last_speed - self.v_min) / (self.v_max - self.v_min)
        remaining = 1.0 - (self.acquired.sum() + self.lost.sum()) / max(1, self.n_obj)
        return np.concatenate([oh, [np.clip(prog, 0, 1), min(rem, 1.0), min(t_phase / 3.0, 2.0),
                                    min(t_carry / 3.0, 2.0), v_cmd, remaining]])

    def _obs(self) -> np.ndarray:
        if self.obs_mode == "phase":
            o = np.asarray(self._phase_obs(), dtype=np.float64)
        else:
            o = super()._obs().astype(np.float64)
        if self.max_accel is not None:
            v_eff = float(np.linalg.norm(getattr(self.ctrl, "cmd_vel", np.zeros(3))))
            o = np.concatenate([o, [(v_eff - self.v_min) / (self.v_max - self.v_min)]])
        return o.astype(np.float32)
