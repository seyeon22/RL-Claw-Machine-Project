"""
claw_env.py
===========
3D 인형뽑기 Gymnasium 환경.

* robot="gantry" (기본): 천장 레일에서 내려오는 인형뽑기 집게 (assets/claw_machine/claw_gantry.urdf)
  robot="panda"        : 바닥에 고정된 Franka Panda 로봇팔 (005_pick_and_place.py 기반)
* 이동 경로(어디로 갈지)는 005_pick_and_place.py 와 같은 규칙 기반 상태기계가 결정한다.
    APPROACH -> DESCEND -> CLOSE -> LIFT -> TRANSPORT -> LOWER -> RELEASE -> (다음 물체)
* RL Agent 는 매 제어 시점마다 a_t = [F_t, v_t] (집게 힘, 이동 속도) 만 결정한다.
* 한 번의 step() = PyBullet 시뮬레이션 frame_skip 스텝 (기본 24 스텝 = 0.1 초).
  상태기계도 시뮬레이션 1 스텝 단위로 진행되므로 이동 도중에 힘/속도가 바뀔 수 있다.
* 물체는 집게에 강제로 붙이지 않는다 (constraint X). 오직 마찰/충돌로만 잡힌다.

Reward (제어 구간마다)
    R = 20*성공 + 2*들어올림 - 10*낙하 - λ1 * (F/Fmax)^2 * (집게를 쥐고 있던 시간 비율) - λ2 * Δt
    - 성공/들어올림 보상은 물체당 1회만 지급.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from pybullet_utils import bullet_client

from claw_controller import (GANTRY_SCENE, CabinetConfig, ClawController, GantryClaw, ObjectSpec, SceneConfig, build_bin,
                             build_cabinet, cube_grasp_yaw, setup_world, spawn_objects)

PHASES = ("APPROACH", "DESCEND", "CLOSE", "LIFT", "TRANSPORT", "LOWER", "RELEASE")
GRIP_PHASES = {"CLOSE", "LIFT", "TRANSPORT", "LOWER"}
CARRY_PHASES = {"LIFT", "TRANSPORT", "LOWER"}


class ClawEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self,
                 num_objects: Union[int, Tuple[int, int]] = (3, 5),
                 robot: str = "gantry",
                 render_mode: Optional[str] = None,
                 realtime: bool = True,
                 frame_skip: int = 24,
                 force_range: Optional[Tuple[float, float]] = None,   # None -> 로봇별 기본값
                 max_force: Optional[float] = None,                   # force_range 상한만 바꿀 때
                 speed_range: Tuple[float, float] = (0.05, 1.0),
                 reward_success: float = 20.0,
                 reward_lift: float = 2.0,
                 penalty_drop: float = 10.0,
                 lambda_force: float = 0.5,
                 lambda_time: float = 1.0,
                 max_steps_per_object: int = 150,
                 max_attempts_per_object: int = 3,
                 observe_object_props: bool = True,     # 질량/마찰/크기 (실제 기계에선 알 수 없음)
                 observe_slip: bool = False,            # 집은 순간 대비 물체가 집게 안에서 밀린 변위
                 random_yaw: bool = True,
                 grip_force: Optional[float] = None,    # 고정 집게 힘 [N] (실제 기계처럼). 주면 행동 = 속도만
                 object_shape: Optional[str] = None,    # "cube" | "sphere" | "mixed" (None -> 씬 기본 cube)
                 bin_inner: Optional[float] = None,     # 획득 구역(배출구) 안쪽 한 변 [m]
                 prize_chute: bool = False,             # 획득한 물체를 배출구 아래로 치움 (상자에 쌓이지 않음)
                 push_prob: float = 0.0,                # 운반 중 공에 외부 충격이 생길 확률 (물체마다, 최대 2회 시도)
                 push_accel: Tuple[float, float] = (5.0, 15.0), # 충격 크기 [m/s^2] (힘 = 공 질량 x 가속도)
                 push_duration: float = 0.05,           # 충격 지속 시간 [s]
                 grasp_offset: float = 0.0,             # 집는 위치 오차 최대값 [m] (0 ~ grasp_offset 균일)
                 scene_cfg: Optional[SceneConfig] = None,
                 cabinet_cfg: Optional[CabinetConfig] = None):
        super().__init__()
        self.num_objects = num_objects
        self.render_mode = render_mode
        self.realtime = realtime
        self.frame_skip = frame_skip
        self.dt = 1. / 240.
        self.v_min, self.v_max = speed_range
        self.r_success, self.r_lift, self.p_drop = reward_success, reward_lift, penalty_drop
        self.lambda_force, self.lambda_time = lambda_force, lambda_time
        self.max_steps_per_object = max_steps_per_object
        self.max_attempts = max_attempts_per_object
        self.observe_props = observe_object_props
        self.observe_slip = observe_slip
        self.random_yaw = random_yaw
        self.cfg = scene_cfg or (GANTRY_SCENE if robot == "gantry" else SceneConfig())
        if object_shape is not None:
            self.cfg = dataclasses.replace(self.cfg, shape=object_shape)
        if bin_inner is not None:
            self.cfg = dataclasses.replace(self.cfg, bin_inner=float(bin_inner))
        self.prize_chute = prize_chute
        self.push_prob, self.push_accel, self.push_duration = push_prob, push_accel, push_duration
        self.grasp_offset = grasp_offset
        self.grip_force = grip_force

        # 상자 안에서 물체가 쌓이지 않도록 투하 지점을 분산
        g = 0.27 * self.cfg.bin_inner
        self.drop_offsets = [(0, 0), (-g, -g), (g, g), (-g, g), (g, -g), (0, -g), (0, g), (-g, 0), (g, 0)]

        # ---------------- PyBullet ----------------
        mode = p.GUI if render_mode == "human" else p.DIRECT
        self.pb = bullet_client.BulletClient(connection_mode=mode)
        if render_mode == "human":
            self.pb.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        setup_world(self.pb, dt=self.dt)
        self.robot = robot
        if robot == "gantry":      # 천장에서 내려오는 인형뽑기 집게
            cab = cabinet_cfg or CabinetConfig()
            build_cabinet(self.pb, cab)
            self.ctrl = GantryClaw(self.pb, dt=self.dt, cabinet=cab)
            self.camera = (1.25, 90, -22, [0.5, 0.0, 0.32])
        elif robot == "panda":     # 바닥 고정 Franka Panda (005 기반)
            self.ctrl = ClawController(self.pb, dt=self.dt)
            self.camera = (1.1, 50, -35, [0.45, 0.0, 0.1])
        else:
            raise ValueError(f"robot must be 'gantry' or 'panda', got {robot!r}")
        if render_mode == "human":
            self.pb.resetDebugVisualizerCamera(*self.camera)
        # 집게 힘 범위 [N]: gantry 는 발 하나당 힘(4발), panda 는 손가락 하나당 힘(2손가락)
        self.f_min, self.f_max = force_range or ((1.0, 10.0) if robot == "gantry" else (1.0, 50.0))
        if max_force is not None:
            self.f_max = float(max_force)
        if grip_force is not None:          # 힘 고정: RL 은 속도만 결정
            self.f_min = self.f_max = float(grip_force)
        # 경로 파라미터는 로봇마다 다름 (손/집게 머리 기준 높이)
        self.travel_z = self.ctrl.travel_z
        self.grasp_clearance = self.ctrl.grasp_clearance
        self.release_z = self.ctrl.release_z
        self.home = self.ctrl.home
        build_bin(self.pb, self.cfg)
        self.objects: list[ObjectSpec] = []
        self._hud_ids: list[int] = []

        # ---------------- Spaces ----------------
        # a = [F, v] in [-1, 1]^2  ->  F in force_range [N], v in speed_range [m/s]
        # grip_force 를 주면 a = [v] (1차원)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1 if grip_force is not None else 2,), dtype=np.float32)
        obs_dim = 33 + (3 if self.observe_props else 0) + (4 if self.observe_slip else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ======================================================================
    # Gym API
    # ======================================================================
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        pb = self.pb
        for o in self.objects:
            pb.removeBody(o.body_id)

        n = self.num_objects
        if options and "num_objects" in options:
            n = options["num_objects"]
        if isinstance(n, (tuple, list)):
            n = int(self.np_random.integers(n[0], n[1] + 1))
        self.n_obj = n

        self.ctrl.reset_to(self.home)
        self.objects = spawn_objects(pb, self.np_random, n, self.cfg, random_yaw=self.random_yaw)
        for _ in range(30):  # 물체 안착
            self.ctrl.hold_position(0.0)
            pb.stepSimulation()

        self.acquired = np.zeros(n, dtype=bool)
        self.lifted = np.zeros(n, dtype=bool)
        self.lost = np.zeros(n, dtype=bool)
        self.fails = np.zeros(n, dtype=int)
        self.steps = 0
        self.max_steps = self.max_steps_per_object * n
        self.last_force = 0.0
        self.last_speed = 0.0
        self.stats = dict(successes=0, lifts=0, drops=0, sim_time=0.0, force_sum=0.0, grip_time=0.0, pushes=0)
        self.pushes = []          # [(시작 carry step, 끝 carry step, 힘 벡터)]  (관측에는 넣지 않음)
        self.carry_steps = 0
        self.push_active = False

        self.target = self._select_target()
        self._set_phase("APPROACH")
        self.grasp_yaw = 0.0
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
        if self.grip_force is not None:
            force, a_v = self.grip_force, a[-1]
        else:
            force, a_v = self.f_min + (a[0] + 1) / 2 * (self.f_max - self.f_min), a[1]
        speed = self.v_min + (a_v + 1) / 2 * (self.v_max - self.v_min)
        self.last_force, self.last_speed = force, speed

        ev = dict(success=0, lift=0, drop=0)
        grip_substeps = 0
        substeps = 0
        for _ in range(self.frame_skip):
            if self.target is None:
                break
            if self.phase in GRIP_PHASES:
                grip_substeps += 1
            self._substep(force, speed, ev)
            substeps += 1
            if self.render_mode == "human":
                if self.robot == "gantry" and substeps % 4 == 0:
                    self._draw_cable()
                if self.realtime:
                    time.sleep(self.dt)
        self.steps += 1

        dt_ctrl = substeps * self.dt
        grip_frac = grip_substeps / self.frame_skip
        # 힘이 고정이면 힘 페널티는 선택과 무관한 상수 -> 0
        f_norm = force / self.f_max if self.grip_force is None else 0.0
        reward = (self.r_success * ev["success"]
                  + self.r_lift * ev["lift"]
                  - self.p_drop * ev["drop"]
                  - self.lambda_force * f_norm ** 2 * grip_frac
                  - self.lambda_time * dt_ctrl)

        self.stats["successes"] += ev["success"]
        self.stats["lifts"] += ev["lift"]
        self.stats["drops"] += ev["drop"]
        self.stats["sim_time"] += dt_ctrl
        self.stats["force_sum"] += force * grip_substeps * self.dt
        self.stats["grip_time"] += grip_substeps * self.dt

        terminated = self.target is None
        truncated = (not terminated) and self.steps >= self.max_steps
        if self.render_mode == "human":
            self._hud(force, speed)
        info = self._info()
        info.update(step_events=ev)
        return self._obs(), float(reward), terminated, truncated, info

    def close(self):
        try:
            self.pb.disconnect()
        except Exception:
            pass

    # ======================================================================
    # 규칙 기반 경로 상태기계 (시뮬레이션 1 스텝)
    # ======================================================================
    def _set_phase(self, name: str):
        self.phase = name
        self.phase_steps = 0
        self.stall_steps = 0

    def _stalled(self, limit=120) -> bool:
        """명령점은 waypoint 에 도착했는데 손이 0.5초 이상 못 따라오면 정체(충돌/끼임)로 판단."""
        self.stall_steps = self.stall_steps + 1 if self.ctrl.cmd_at_target else 0
        return self.stall_steps > limit

    def _obj_pose(self, i: int):
        pos, orn = self.pb.getBasePositionAndOrientation(self.objects[i].body_id)
        return np.array(pos), orn

    def _is_held(self, i: int) -> bool:
        pos, _ = self._obj_pose(i)
        return np.linalg.norm(pos - self.ctrl.grasp_center()) < 0.5 * self.objects[i].size + 0.02

    def _in_bin(self, pos) -> bool:
        cx, cy = self.cfg.bin_center
        h = self.cfg.bin_inner / 2
        return abs(pos[0] - cx) < h and abs(pos[1] - cy) < h and pos[2] < self.cfg.bin_wall_h + 0.06

    def _out_of_play(self, pos) -> bool:
        x0, x1 = self.cfg.pick_x
        y0, y1 = self.cfg.pick_y
        m = 0.08
        in_pick = (x0 - m) < pos[0] < (x1 + m) and (y0 - m) < pos[1] < (y1 + m)
        return pos[2] < -0.05 or not in_pick

    def _schedule_pushes(self):
        """운반 시작 시점에 외부 충격 일정을 정한다 (운반 시작 후 0.1~2.5초 사이, 최대 2회)."""
        self.carry_steps = 0
        self.pushes = []
        n_dur = max(1, int(round(self.push_duration / self.dt)))
        for _ in range(2):
            if self.np_random.random() < self.push_prob:
                t0 = int(self.np_random.uniform(0.1, 2.5) / self.dt)
                mag = self.np_random.uniform(*self.push_accel) * self.objects[self.target].mass
                th = self.np_random.uniform(0, 2 * math.pi)
                d = np.array([math.cos(th), math.sin(th), self.np_random.uniform(-0.5, 0.5)])
                self.pushes.append((t0, t0 + n_dur, mag * d / np.linalg.norm(d)))

    def _apply_push(self):
        self.push_active = False
        if self.target is None or self.phase not in CARRY_PHASES:
            return
        self.carry_steps += 1
        for t0, t1, f in self.pushes:
            if t0 <= self.carry_steps < t1:
                if self.carry_steps == t0:
                    self.stats["pushes"] += 1
                self.push_active = True
                self.pb.applyExternalForce(self.objects[self.target].body_id, -1, f.tolist(),
                                           self._obj_pose(self.target)[0].tolist(), p.WORLD_FRAME)

    def _to_prize_shelf(self, k: int):
        """배출구로 떨어진 경품을 기계 밖 선반으로 옮긴다 (상자 안에 쌓여 튕겨 나오지 않도록)."""
        n = int(self.acquired.sum()) - 1
        o = self.objects[k]
        pos = [1.0 + 0.08 * (n // 6), -0.30 + 0.08 * (n % 6), o.size / 2 + 0.002]
        self.pb.resetBasePositionAndOrientation(o.body_id, pos, [0, 0, 0, 1])
        self.pb.resetBaseVelocity(o.body_id, [0, 0, 0], [0, 0, 0])

    def _select_target(self) -> Optional[int]:
        cands = [i for i in range(len(self.objects)) if not (self.acquired[i] or self.lost[i])]
        if not cands:
            return None
        hand = self.ctrl.hand_pos()[:2]
        return min(cands, key=lambda i: np.linalg.norm(self._obj_pose(i)[0][:2] - hand))

    def _fail_current(self, ev, count_drop: bool):
        i = self.target
        if count_drop:
            ev["drop"] += 1
        self.fails[i] += 1
        if self.fails[i] >= self.max_attempts:
            self.lost[i] = True
        self.ctrl.release()
        self.target = self._select_target()
        self._set_phase("APPROACH")

    def _substep(self, force: float, speed: float, ev: dict):
        c, pb = self.ctrl, self.pb
        i = self.target
        self.phase_steps += 1
        if self.phase in GRIP_PHASES:
            c.grip(force)  # 매 스텝 최대 힘 갱신 -> 운반 도중에도 힘 변경 가능

        ph = self.phase
        if ph == "APPROACH":
            pos, orn = self._obj_pose(i)
            self.grasp_yaw = cube_grasp_yaw(orn) if self.objects[i].shape == "cube" else 0.0
            if c.move_step([pos[0], pos[1], self.travel_z], self.grasp_yaw, speed, tol=0.015) or self._stalled():
                off = np.zeros(2)
                if self.grasp_offset > 0:     # 집게가 공 중심을 정확히 못 맞춤 (실제 기계의 위치 오차)
                    r = self.np_random.uniform(0, self.grasp_offset)
                    th = self.np_random.uniform(0, 2 * math.pi)
                    off = r * np.array([math.cos(th), math.sin(th)])
                self.grasp_pos = np.array([pos[0] + off[0], pos[1] + off[1], pos[2] + self.grasp_clearance])
                self._set_phase("DESCEND")
        elif ph == "DESCEND":
            if c.move_step(self.grasp_pos, self.grasp_yaw, speed, tol=0.008):
                c.grip(force)
                self._set_phase("CLOSE")
            elif self._stalled():   # 너무 빠른 하강으로 물체를 치는 등 -> 파지 시도 실패
                self._fail_current(ev, count_drop=False)
                pb.stepSimulation()
                return
        elif ph == "CLOSE":
            c.hold_position(self.grasp_yaw)
            settled = self.phase_steps > 24 and c.finger_speed() < 0.005
            if settled or self.phase_steps > 96:
                self.lift_z0 = self._obj_pose(i)[0][2]
                self.grasp_rel0 = self._obj_pose(i)[0] - c.grasp_center()   # 미끄러짐 기준점
                ox, oy = self.drop_offsets[int(self.acquired.sum()) % len(self.drop_offsets)]
                self.drop_xy = (self.cfg.bin_center[0] + ox, self.cfg.bin_center[1] + oy)
                self._schedule_pushes()
                self._set_phase("LIFT")
        elif ph == "LIFT":
            if c.move_step([self.grasp_pos[0], self.grasp_pos[1], self.travel_z], self.grasp_yaw, speed, tol=0.02) or self._stalled():
                self._set_phase("TRANSPORT")
        elif ph == "TRANSPORT":
            bx, by = self.drop_xy
            if c.move_step([bx, by, self.travel_z], self.grasp_yaw, speed, tol=0.02) or self._stalled():
                self._set_phase("LOWER")
        elif ph == "LOWER":
            bx, by = self.drop_xy
            if c.move_step([bx, by, self.release_z], self.grasp_yaw, speed, tol=0.015) or self._stalled():
                c.release()
                self._set_phase("RELEASE")
        elif ph == "RELEASE":
            c.hold_position(self.grasp_yaw)
            if self.phase_steps > 60:
                if not self.acquired[i]:       # 상자 밖으로 튕겨나감 -> 실패 1회
                    self.fails[i] += 1
                    if self.fails[i] >= self.max_attempts:
                        self.lost[i] = True
                self.target = self._select_target()
                self._set_phase("APPROACH")

        self._apply_push()
        pb.stepSimulation()

        # ---------------- 이벤트 판정 ----------------
        for k, o in enumerate(self.objects):
            if self.acquired[k] or self.lost[k]:
                continue
            pos, _ = self._obj_pose(k)
            carrying = (k == self.target and self.phase in CARRY_PHASES)
            if not carrying and self._in_bin(pos):
                self.acquired[k] = True
                ev["success"] += 1
                if self.prize_chute:
                    self._to_prize_shelf(k)
            elif not carrying and self._out_of_play(pos) and not (k == self.target and self.phase == "RELEASE"):
                self.lost[k] = True

        if self.target is not None and (self.acquired[self.target] or self.lost[self.target]) \
                and self.phase != "RELEASE":
            self.target = self._select_target()
            self._set_phase("APPROACH")
            return

        if self.target is not None and self.phase in CARRY_PHASES:
            t = self.target
            if not self._is_held(t):
                self._fail_current(ev, count_drop=True)          # 낙하
                return
            if not self.lifted[t] and self._obj_pose(t)[0][2] > self.lift_z0 + 0.05:
                self.lifted[t] = True
                ev["lift"] += 1

        if self.target is not None and self.phase_steps > int(15.0 / self.dt):  # 안전 타임아웃
            self._fail_current(ev, count_drop=False)

    # ======================================================================
    # Observation:  s = [P_c, V_c, P_o, V_o, P_o-P_grasp, F_cmd, F_meas, Contact(2), D_vec, D,
    #                    phase one-hot, finger width, remaining ratio, v_cmd, (mass, friction, size)]
    # ======================================================================
    def _obs(self) -> np.ndarray:
        c = self.ctrl
        hand_p, hand_v = c.hand_pos(), c.hand_vel()
        bin_p = np.array([*self.cfg.bin_center, self.cfg.bin_wall_h])
        phase_oh = np.zeros(len(PHASES))
        if self.target is None:
            obj_p = obj_v = rel = np.zeros(3)
            cl = cr = False
            f_meas = 0.0
            props = np.zeros(3)
        else:
            o = self.objects[self.target]
            obj_p, _ = self._obj_pose(self.target)
            obj_v = np.array(self.pb.getBaseVelocity(o.body_id)[0])
            rel = np.clip((obj_p - c.grasp_center()) * 10.0, -3, 3)
            cl, cr, f_meas = c.finger_contacts(o.body_id)
            phase_oh[PHASES.index(self.phase)] = 1.0
            mr, fr, sr = self.cfg.mass_range, self.cfg.friction_range, self.cfg.size_range
            props = np.array([(o.mass - mr[0]) / (mr[1] - mr[0]),
                              (o.friction - fr[0]) / (fr[1] - fr[0]),
                              (o.size - sr[0]) / (sr[1] - sr[0])]) * 2 - 1
        d_vec = bin_p - obj_p if self.target is not None else np.zeros(3)
        remaining = 1.0 - (self.acquired.sum() + self.lost.sum()) / max(1, self.n_obj)
        f_cmd = c.grip_force_cmd / self.f_max
        v_cmd = (self.last_speed - self.v_min) / (self.v_max - self.v_min)
        parts = [hand_p, np.clip(hand_v, -3, 3), obj_p, np.clip(obj_v, -3, 3), rel,
                 [f_cmd, min(f_meas / self.f_max, 3.0), float(cl), float(cr)],
                 d_vec, [np.linalg.norm(d_vec)], phase_oh,
                 [c.opening(), remaining, v_cmd]]
        if self.observe_props:
            parts.append(props)
        if self.observe_slip:
            # 카메라로 보이는 물체 위치만으로 계산 가능한 값: 집은 뒤 물체가 집게 기준으로 얼마나 밀렸나
            slip = np.zeros(3)
            if self.target is not None and self.phase in CARRY_PHASES:
                slip = (obj_p - c.grasp_center()) - self.grasp_rel0
            slip = np.clip(slip * 20.0, -3, 3)
            parts.append(np.concatenate([slip, [np.linalg.norm(slip)]]))
        return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in parts]).astype(np.float32)

    def _info(self) -> dict:
        s = self.stats
        return dict(n_objects=self.n_obj, acquired=int(self.acquired.sum()), lost=int(self.lost.sum()),
                    pushes=s["pushes"],
                    successes=s["successes"], lifts=s["lifts"], drops=s["drops"],
                    sim_time=s["sim_time"],
                    mean_grip_force=(s["force_sum"] / s["grip_time"]) if s["grip_time"] > 0 else 0.0,
                    success_rate=float(self.acquired.sum()) / max(1, self.n_obj),
                    phase=self.phase, target=self.target)

    def _draw_cable(self, n_seg=16, seg_len=0.05):
        """캐리지 ~ 집게 머리를 잇는 케이블 (표시 전용, 물리 영향 없음).
        길이가 변하므로 짧은 원통 조각들을 두 점 사이에 고르게 배치한다."""
        pb = self.pb
        if not getattr(self, "_cable_segs", None):
            vis = pb.createVisualShape(p.GEOM_CYLINDER, radius=0.004, length=seg_len, rgbaColor=[0.1, 0.1, 0.1, 1])
            self._cable_segs = [pb.createMultiBody(0, -1, vis, [0, 0, -1]) for _ in range(n_seg)]
        a = self.ctrl.carriage_pos()
        b = self.ctrl.hand_pos() + np.array([0, 0, 0.07])
        for k, seg in enumerate(self._cable_segs):
            t = (k + 0.5) / len(self._cable_segs)
            pb.resetBasePositionAndOrientation(seg, (a + (b - a) * t).tolist(), [0, 0, 0, 1])

    def render_image(self, width=640, height=480):
        """현재 장면을 RGB 이미지로 반환 (DIRECT 모드에서도 동작)."""
        if self.robot == "gantry":
            self._draw_cable()
        dist, yaw, pitch, tgt = self.camera
        view = self.pb.computeViewMatrixFromYawPitchRoll(tgt, dist, yaw, pitch, 0, 2)
        proj = self.pb.computeProjectionMatrixFOV(60, width / height, 0.01, 10)
        img = self.pb.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER)[2]
        return np.reshape(img, (height, width, 4))[:, :, :3].astype(np.uint8)

    def _hud(self, force, speed):
        x0, y0, z0 = (0.85, -0.50, 1.12) if self.robot == "gantry" else (0.0, -0.55, 0.62)
        txt = [f"Phase: {self.phase}",
               f"Force: {force:5.1f} N   Speed: {speed:4.2f} m/s",
               f"Acquired {int(self.acquired.sum())}/{self.n_obj}   Drops {self.stats['drops']}"]
        if not self._hud_ids:
            self._hud_ids = [self.pb.addUserDebugText(t, [x0, y0, z0 - 0.07 * k], [0.1, 0.1, 0.1], 1.4)
                             for k, t in enumerate(txt)]
        else:
            for k, t in enumerate(txt):
                self.pb.addUserDebugText(t, [x0, y0, z0 - 0.07 * k], [0.1, 0.1, 0.1], 1.4,
                                         replaceItemUniqueId=self._hud_ids[k])
