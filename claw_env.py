from __future__ import annotations

import dataclasses
import math
import time
from typing import Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from pybullet_utils import bullet_client

from claw_controller import (GANTRY_SCENE, CabinetConfig, CabinetVisual, ClawController, GantryClaw, ObjectSpec, SceneConfig,
                             build_bin, build_cabinet, cube_grasp_yaw, setup_world, spawn_objects)

# GUI 카메라 (거리, yaw, pitch, 목표점). 표시 전용 (물리 결과와 무관)
GANTRY_CAMERA = (1.15, 90, -18, [0.50, 0.05, 0.40])     # 기계 전체를 정면에서 (통 왼쪽, 배출구 오른쪽, 기계는 화면 가운데)
CLOSE_CAMERA = (0.70, 90, -42, [0.48, 0.08, 0.08])      # 확대: 통(왼쪽)과 배출구(오른쪽)를 정면 위에서
DIAGONAL_CAMERA = (1.05, 64, -24, [0.445, -0.063, 0.42])  # 기계 전체를 비스듬히 (입체감)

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
                 cabinet_cfg: Optional[CabinetConfig] = None,
                 cabinet_visual: Optional[CabinetVisual] = None):    # 기계 외관 (표시 전용, 물리 결과에 영향 없음)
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
        self.pb = bullet_client.BulletClient(connection_mode=mode,
                                             options="--width=1280 --height=860" if render_mode == "human" else "")
        if render_mode == "human":
            self.pb.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        setup_world(self.pb, dt=self.dt)
        self.robot = robot
        if robot == "gantry":      # 천장에서 내려오는 인형뽑기 집게
            cab = cabinet_cfg or CabinetConfig()
            build_cabinet(self.pb, cab, cabinet_visual)
            self.ctrl = GantryClaw(self.pb, dt=self.dt, cabinet=cab, visual=cabinet_visual)
            self.camera = GANTRY_CAMERA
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
        self.objects = self._spawn_objects(n)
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

    def _spawn_objects(self, n: int) -> list:
        return spawn_objects(self.pb, self.np_random, n, self.cfg, random_yaw=self.random_yaw)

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
                    self._realtime_sleep()
        self.steps += 1

        dt_ctrl = substeps * self.dt
        grip_frac = grip_substeps / self.frame_skip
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

    def _realtime_sleep(self):
        time.sleep(self.dt)

    def close(self):
        try:
            self.pb.disconnect()
        except Exception:
            pass

    def _set_phase(self, name: str):
        self.phase = name
        self.phase_steps = 0
        self.stall_steps = 0

    def _stalled(self, limit=120) -> bool:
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

import functools
from collections import deque

from claw_controller import PALETTE, AccelLimitedGantry

PIT_C = (0.50, -0.14)                                  # 물체 통 중심 (x, y) [m]. 집게는 이 위에서 출발한다
CAM = np.array([PIT_C[0] + 0.55, PIT_C[1], 0.40])      # 가림 판정용 카메라 위치 (통 앞쪽 위)
BUDGET = 30.0                                          # 한 판 제한 시간 [s]
GAMMA = 0.997                                          # 0.1초 스텝. 유효 지평 1/(1-γ) ≈ 33초 ≈ 한 판
REWARDS = {                                            # (성공, 집기 실패, 운반 중 낙하). 이동·힘·시간 보상은 없음
    "R1": (20.0, 0.0, 0.0),                            # 성공만
    "R2": (20.0, -10.0, 0.0),                          # + 집기 실패 벌점
    "R3": (20.0, -10.0, -5.0),                         # + 낙하 벌점 (기본, 제안 방식)
    "R4": (20.0, -5.0, -5.0),                          # 집기 실패 벌점을 줄임
}
# 직육면체 적재 설정: 통 안쪽 크기 [m], 길이·너비·높이 [m], 질량 [kg], 마찰계수 (물체마다 무작위. 질량·마찰은 정책에 주지 않음)
CUBOID = dict(pit=(0.16, 0.16), L=(0.05, 0.09), W=(0.03, 0.05), H=(0.02, 0.04), mass=(0.05, 0.6), friction=(0.25, 1.0))
D_OFF = 0.015                                          # 3x3 집기 후보 간격 [m]
OFFS = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float)     # 후보 j = 0..8 (월드 x·y = 집게 발 방향)
CENTER = 4                                             # 가운데 후보
NC = len(OFFS)
N_MAX = 14                                             # 상위 관측의 최대 물체 수
F_OBJ, F_CAND, F_GLOB = 19, 9, 5                       # 상위 관측: 물체마다 / 후보마다 / 전역 특징 수
PO_FRAME = 33                                          # 하위 관측: 카메라·엔코더 프레임
EXTRA = 8                                              # + 목표 물체 반크기 3, 긴 축 방향 2, 고른 오프셋 2, 남은 시간 1
FRAME = PO_FRAME + EXTRA                               # 41 = 하위 정책 관측 차원


COT = 1.0 / math.tan(0.32)          # 열린 발의 기울기 (발 회전축: 머리 아래 3cm, 중심에서 5cm)
PRONG_PTS = np.array([(r, t) for r in (0.055, 0.065, 0.075, 0.085) for t in (-0.011, 0.0, 0.011)])     # (반지름, 접선) 발 위의 점
PRONG_DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], float)


def geom(pos, quats, dims):
    n = len(pos)
    R = np.array([np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3) for q in quats]) if n else np.zeros((0, 3, 3))
    half = dims / 2
    ext = np.einsum("nij,nj->ni", np.abs(R), half)                 # 월드 축 정렬 반크기
    up = np.abs(R[:, 2, :])                                         # 각 상자 축의 수직 성분
    d1 = np.zeros((n, 2))
    for i in range(n):
        k = np.argsort(up[i])[:2]                                   # 가장 수평인 두 축
        a = k[np.argmax(half[i, k] * np.linalg.norm(R[i, :2, k].T, axis=0))]     # 그중 투영이 긴 축 = 긴 축
        v = R[i, :2, a]
        d1[i] = v / max(np.linalg.norm(v), 1e-9)
    d2 = np.c_[-d1[:, 1], d1[:, 0]]
    h1 = np.einsum("nk,nk->n", np.abs(np.einsum("nj,njk->nk", d1, R[:, :2, :])), half)    # 그 방향으로의 투영 반폭
    h2 = np.einsum("nk,nk->n", np.abs(np.einsum("nj,njk->nk", d2, R[:, :2, :])), half)
    top = pos[:, 2] + ext[:, 2]
    return dict(pos=pos, R=R, ext=ext, d1=d1, d2=d2, h1=h1, h2=h2, top=top, bot=pos[:, 2] - ext[:, 2], flat=up.max(1))


def _inside_all(G, xy, margin=0.0):
    r = xy[..., None, :] - G["pos"][:, :2]
    u = np.abs(np.einsum("...kc,kc->...k", r, G["d1"]))
    v = np.abs(np.einsum("...kc,kc->...k", r, G["d2"]))
    return (u <= G["h1"] + margin) & (v <= G["h2"] + margin)


def coverage(G):
    n = len(G["pos"])
    if n == 0:
        return np.zeros(0)
    u = np.array([-0.66, 0, 0.66])
    pts = G["pos"][:, None, None, :2] + (u[None, :, None, None] * (G["h1"][:, None] * G["d1"])[:, None, None]
                                         + u[None, None, :, None] * (G["h2"][:, None] * G["d2"])[:, None, None])
    pts = pts.reshape(n, 9, 2)
    ins = _inside_all(G, pts)                                                       # [i, 9, k]
    z, bot, top = G["pos"][:, 2], G["bot"], G["top"]
    ok = (z[None, :] > z[:, None] + 0.01) & (bot[None, :] > top[:, None] - 0.015)     # [i, k]
    np.fill_diagonal(ok, False)
    return (ins & ok[:, None, :]).any(-1).mean(1)


def above_count(G):
    n = len(G["pos"])
    ins = _inside_all(G, G["pos"][:, :2])
    hi = G["pos"][None, :, 2] > G["pos"][:, None, 2] + 0.01
    np.fill_diagonal(hi, False)
    return (ins & hi).sum(1) if n else np.zeros(0)


def cand_block_all(G):
    n = len(G["pos"])
    if n == 0:
        return np.zeros((0, NC, 4))
    perp = np.c_[-PRONG_DIRS[:, 1], PRONG_DIRS[:, 0]]
    loc = PRONG_PTS[None, :, :1] * PRONG_DIRS[:, None] + PRONG_PTS[None, :, 1:] * perp[:, None]       # [4, P, 2]
    g = G["pos"][:, None, :2] + D_OFF * OFFS[None]                                                     # [n, 9, 2]
    pts = g[:, :, None, None] + loc[None, None]                                                       # [n, 9, 4, P, 2]
    zr = G["pos"][:, 2, None] + 0.09 - (PRONG_PTS[:, 0] - 0.05) * COT                                 # [n, P]
    ins = _inside_all(G, pts, 0.004)                                                                  # [n, 9, 4, P, k]
    dep = G["top"][None, None, None, None, :] - zr[:, None, None, :, None]
    return np.where(ins, dep, 0.0).max(axis=(-1, -2)).clip(min=0.0)


def cand_local(G, i):
    r = D_OFF * OFFS
    return np.c_[r @ G["d1"][i] / G["h1"][i], r @ G["d2"][i] / G["h2"][i]]


def cand_valid(G, i, margin=0.005):
    r = D_OFF * OFFS
    v = (np.abs(r @ G["d1"][i]) <= G["h1"][i] - margin) & (np.abs(r @ G["d2"][i]) <= G["h2"][i] - margin)
    v[CENTER] = True
    return v


def _rand_quat(rng):
    q = rng.normal(size=4)
    return (q / np.linalg.norm(q)).tolist()


# 하위 제어 환경
class CuboidClawEnv(ClawEnv):

    def __init__(self, layout=None, num_objects=(6, 10), obs_noise=0.005, obs_delay=0.05, occl=0.15, budget=BUDGET,
                 reward="R3", render_mode=None, realtime=True):
        self.need_choice = False
        super().__init__(num_objects=tuple(num_objects), robot="gantry", render_mode=render_mode, realtime=realtime,
                         bin_inner=0.16, prize_chute=True, push_prob=0.0, grasp_offset=0.01,
                         max_steps_per_object=10 ** 6, max_attempts_per_object=10 ** 6)
        self.r_success = self.r_lift = self.p_drop = self.lambda_force = self.lambda_time = 0.0
        self.max_accel = 12.0
        self.ctrl.__class__ = AccelLimitedGantry
        self.ctrl.max_accel = self.max_accel
        self.ctrl.cmd_vel = np.zeros(3)
        self.sim_steps = 0

        self.obs_noise = float(obs_noise)
        self.delay_steps = int(round(obs_delay / self.dt))
        self.obs_delay = self.delay_steps * self.dt
        self.obs_rng = np.random.default_rng(12345)
        self._buf = deque(maxlen=self.delay_steps + 1)
        self._buf_target = None
        self.rel0_meas = np.zeros(3)
        self.last_meas = None
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(FRAME,), dtype=np.float32)

        self.walls = []
        self.home = np.array([*PIT_C, self.travel_z])          # 천장에 매달려 더미 바로 위에서 시작 (실제 인형뽑기처럼)
        for name in ("getBasePositionAndOrientation", "getLinkState", "setJointMotorControl2", "getContactPoints",
                     "stepSimulation", "getBaseVelocity", "getJointState"):      # BulletClient 의 속성 조회 비용 제거 (결과 같음)
            setattr(self.pb, name, functools.partial(getattr(p, name), physicsClientId=self.pb._client))
        self.pb.setPhysicsEngineParameter(numSolverIterations=20)      # 기본 50. 성공률 차이 없이 약 1.4배 빠름
        self.set_layout(layout or {})

        self.occl = occl
        self.occl_rng = np.random.default_rng(0)
        self._seen = None
        self.n_frames = self.n_hidden = 0
        self.budget = budget
        self.set_reward(reward)
        self.offset = np.zeros(2)
        self.cand = CENTER
        self.ph_time = {k: 0.0 for k in PHASES}
        self._ph_t0 = 0
        self.n_bounce = 0
        self.hud_title = ""
        self._hud_last = (0.0, 0.0)
        self._wall0 = None

    def set_reward(self, name):
        self.reward = name
        self.r_succ, self.r_miss, self.r_air = REWARDS[name]

    def set_layout(self, layout: dict):
        self.layout = dict(CUBOID, **layout)
        for w in self.walls:
            self.pb.removeBody(w)
        self.walls = []
        hx, hy, t, h = self.layout["pit"][0] / 2, self.layout["pit"][1] / 2, 0.01, 0.10
        for ox, oy, ax, ay in ((hx + t, 0, t, hy + 2 * t), (-hx - t, 0, t, hy + 2 * t), (0, hy + t, hx, t), (0, -hy - t, hx, t)):
            col = self.pb.createCollisionShape(p.GEOM_BOX, halfExtents=[ax, ay, h / 2])
            vis = self.pb.createVisualShape(p.GEOM_BOX, halfExtents=[ax, ay, h / 2], rgbaColor=[0.6, 0.7, 0.9, 0.35])
            w = self.pb.createMultiBody(0, col, vis, [PIT_C[0] + ox, PIT_C[1] + oy, h / 2])
            for j in range(-1, self.pb.getNumJoints(self.ctrl.body)):     # 벽은 물체만 막는다 (집게는 통과)
                self.pb.setCollisionFilterPair(self.ctrl.body, w, j, -1, 0)
            self.walls.append(w)

    def _spawn_objects(self, n):
        pb, rng, L = self.pb, self.np_random, self.layout
        wx, wy = L["pit"]
        dims = [np.array([rng.uniform(*L["L"]), rng.uniform(*L["W"]), rng.uniform(*L["H"])]) for _ in range(n)]
        pts = []
        for d in dims:                 # 통 위에서 겹치지 않는 가장 낮은 높이 (외접구 기준)
            r = 0.5 * np.linalg.norm(d)
            q = np.array([PIT_C[0] + rng.uniform(-wx / 2 + 0.03, wx / 2 - 0.03), PIT_C[1] + rng.uniform(-wy / 2 + 0.03, wy / 2 - 0.03), r + 0.01])
            while any(np.linalg.norm(q - q2) < r + r2 for q2, r2 in pts):
                q[2] += 0.01
            pts.append((q, r))
        objs = []
        for i, (d, (q, _)) in enumerate(zip(dims, pts)):
            mass, fric = float(rng.uniform(*L["mass"])), float(rng.uniform(*L["friction"]))
            color = PALETTE[i % len(PALETTE)]
            col = pb.createCollisionShape(p.GEOM_BOX, halfExtents=(d / 2).tolist())
            vis = pb.createVisualShape(p.GEOM_BOX, halfExtents=(d / 2).tolist(), rgbaColor=color)
            b = pb.createMultiBody(mass, col, vis, q.tolist(), _rand_quat(rng))
            pb.changeDynamics(b, -1, lateralFriction=fric, spinningFriction=0.001, rollingFriction=1e-4, restitution=0.1)
            o = ObjectSpec(b, float(d.max()), mass, fric, q.copy(), color, "cuboid")
            o.dims = d
            objs.append(o)
        claw = self.ctrl.body
        links = range(-1, pb.getNumJoints(claw))      # 쌓이는 동안만 집게와의 충돌을 끈다 (집게는 더미 위에 있음)
        for o in objs:
            for j in links:
                pb.setCollisionFilterPair(claw, o.body_id, j, -1, 0)
        for k in range(1200):
            pb.stepSimulation()
            if k > 120 and k % 20 == 0 and all(np.linalg.norm(pb.getBaseVelocity(o.body_id)[0]) < 0.01 and
                                               np.linalg.norm(pb.getBaseVelocity(o.body_id)[1]) < 0.1 for o in objs):
                break
        for o in objs:
            for j in links:
                pb.setCollisionFilterPair(claw, o.body_id, j, -1, 1)
        return objs

    # gym
    def reset(self, seed=None, options=None):
        self.ph_time = {k: 0.0 for k in PHASES}
        self._ph_t0 = 0
        self.n_bounce = 0
        self.offset = np.zeros(2)
        self.cand = CENTER
        if seed is not None:           # 관측 잡음·가림은 별도 RNG: 같은 시드면 물리(배치·조준 오차)는 관측 설정과 무관하게 같다
            self.occl_rng = np.random.default_rng(int(seed) + 424_242)
            self.obs_rng = np.random.default_rng(int(seed) + 987_654_321)
        self._seen = None
        self.n_frames = self.n_hidden = 0
        self.need_choice = False
        self.rising = False
        self._buf.clear()
        self._buf_target = None
        self.rel0_meas = np.zeros(3)
        self.last_meas = None
        self.sim_steps = 0
        _, info = super().reset(seed=seed, options=options)
        obs = self._frame()
        for o in self.objects:         # 멈춘 물체는 건드릴 때까지 계산을 쉰다
            self.pb.changeDynamics(o.body_id, -1, activationState=p.ACTIVATION_STATE_ENABLE_SLEEPING)
        self.n_miss = self.n_air = 0
        self.need_choice = True
        return obs, info

    def step(self, action):
        s0 = (self.stats["successes"], self.n_miss, self.n_air + self.n_bounce)
        a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
        _, _, term, trunc, info = super().step(a[:2])
        obs = self._frame()
        ds, dm, da = self.stats["successes"] - s0[0], self.n_miss - s0[1], self.n_air + self.n_bounce - s0[2]
        r = self.r_succ * ds + self.r_miss * dm + self.r_air * da
        info.update(ds=ds, dm=dm, da=da)
        if self.render_mode == "human":
            self.draw_hud()
        return obs, float(r), term, trunc, info

    def valid(self):
        return ~(self.acquired | self.lost)

    def force_target(self, k: int):
        self.need_choice = False
        self.target = int(k)
        self._set_phase("APPROACH")
        return self._frame()

    def episode_return(self):
        return self.r_succ * self.stats["successes"] + self.r_miss * self.n_miss + self.r_air * (self.n_air + self.n_bounce)

    def phase_times(self):
        t = dict(self.ph_time)
        if self.target is not None and self.phase in t:
            t[self.phase] += (self.sim_steps - self._ph_t0) * self.dt
        return t

    def _select_target(self):
        if not self.valid().any():
            return None
        self.need_choice = True
        return int(np.flatnonzero(self.valid())[0])      # 임시 목표. 상위 정책이 곧 바꾼다

    def _set_phase(self, name):
        if getattr(self, "phase", None) in self.ph_time:          # 단계별 시간 기록
            self.ph_time[self.phase] += (self.sim_steps - self._ph_t0) * self.dt
        self._ph_t0 = self.sim_steps
        if name == "DESCEND" and self.target is not None:     # 조준(위치 오차 포함)이 끝나면 고른 후보만큼 옮겨서 내려간다
            self.grasp_pos = np.array(self.grasp_pos, float) + np.array([*self.offset, 0.0])
        if name == "LIFT" and self.target is not None:        # 미끄러짐 기준점도 측정값으로
            self.rel0_meas = self._measure() - self.ctrl.grasp_center()
        super()._set_phase(name)

    def _substep(self, force, speed, ev):
        if self.phase == "RELEASE" and self.target is not None and self.phase_steps == 60 and not self.acquired[self.target]:
            self.n_bounce += 1          # 배출구에서 튕겨 나감 (다음 서브스텝에 실패 처리됨) -> 낙하로 센다
        if self.need_choice:
            return
        c = self.ctrl

        if self.phase == "APPROACH" and c.cmd_pos[2] < self.travel_z - 0.02:
            self.rising = True
        if self.rising and self.phase == "APPROACH":
            self.sim_steps += 1
            c.move_step([c.cmd_pos[0], c.cmd_pos[1], self.travel_z], c.cmd_yaw, speed)
            self.pb.stepSimulation()
            self._record_pos()
            if c.cmd_pos[2] >= self.travel_z - 0.002:
                self.rising = False
            return

        if self.phase == "DESCEND" and c.cmd_pos[2] > self.travel_z - 0.02 \
                and np.linalg.norm(c.cmd_pos[:2] - self.grasp_pos[:2]) > 5e-4:
            self.sim_steps += 1
            c.move_step([self.grasp_pos[0], self.grasp_pos[1], self.travel_z], self.grasp_yaw, speed)
            self.pb.stepSimulation()
            self._record_pos()
            return
        self.rising = False
        self.sim_steps += 1
        super()._substep(force, speed, ev)
        self._record_pos()

    def _fail_current(self, ev, count_drop):
        if count_drop and self._obj_pose(self.target)[0][2] > self.lift_z0 + 0.05:
            self.n_air += 1           # 들어 올린 뒤 떨어뜨림 = 운반 중 낙하
        else:
            self.n_miss += 1          # 들어 올리기 전에 놓침 / 내려가다 막힘 = 집기 실패
        super()._fail_current(ev, count_drop)

    # 카메라 측정
    def _record_pos(self):
        if self.target != self._buf_target:
            self._buf.clear()
            self._buf_target = self.target
        if self.target is not None:
            self._buf.append(self._obj_pose(self.target)[0])

    def _measure(self) -> np.ndarray:
        if self.target != self._buf_target or not self._buf:
            self._buf.clear()
            self._buf_target = self.target
            self._buf.append(self._obj_pose(self.target)[0])
        k = min(self.delay_steps, len(self._buf) - 1)       # 목표가 바뀐 직후엔 버퍼가 짧다 (가장 오래된 값)
        z = np.asarray(self._buf[-1 - k], dtype=float)
        z = z + (self.obs_rng.normal(0.0, self.obs_noise, 3) if self.obs_noise > 0 else np.zeros(3))
        if self.occl is None or self.target is None:
            return z
        if self._seen is None or self._seen[0] != self.target:
            self._seen = (self.target, z)
        self.n_frames += 1
        if self._visible():
            self._seen = (self.target, z)
            return z
        self.n_hidden += 1
        return self._seen[1].copy()

    def _visible(self):
        if self.occl_rng.random() < self.occl:
            return False
        t = self._obj_pose(self.target)[0]
        u = t - CAM
        L = np.linalg.norm(u)
        u = u / L
        rt = self.objects[self.target].size / 2
        for i in np.flatnonzero(self.valid()):
            if i == self.target:
                continue
            q = self._obj_pose(i)[0] - CAM
            s = q @ u
            if 0 < s < L - rt and np.linalg.norm(q - s * u) < 0.6 * (rt + self.objects[i].size / 2):
                return False
        return True

    # 관측
    def _obs(self) -> np.ndarray:
        return np.zeros(self.observation_space.shape, dtype=np.float32)    # reset/step 에서 _frame() 으로 교체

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
        v_eff = float(np.linalg.norm(getattr(c, "cmd_vel", np.zeros(3))))
        parts = [hand_p, np.clip(hand_v, -3, 3), obj_p, rel, [f_cmd, contact], d_vec, [np.linalg.norm(d_vec)],
                 oh, [c.opening(), remaining, v_cmd], slip, [np.linalg.norm(slip)], [(v_eff - self.v_min) / (self.v_max - self.v_min)]]
        f = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in parts]).astype(np.float32)
        x = np.zeros(EXTRA, np.float32)
        if self.target is not None:
            o = self.objects[self.target]
            pos, q = self._obj_pose(self.target)
            G = geom(np.array([pos]), [q], o.dims[None])
            th = math.atan2(G["d1"][0, 1], G["d1"][0, 0])
            x[:7] = [*(G["ext"][0] * 20), math.sin(2 * th), math.cos(2 * th), *self.offset / D_OFF]
        x[7] = max(0.0, self.budget - self.sim_steps * self.dt) / BUDGET
        return np.concatenate([f, x]).astype(np.float32)

    # GUI 화면 정보
    def _draw_cable(self, n_seg=16, seg_len=0.05):
        """ClawEnv.step 이 서브스텝마다 부르는 케이블 표시는 끈다. ClawEnv 는 시각 전용 body 를 만드는데 그것도 물리 결과를 바꾸므로,
        여기서는 물리 영향이 없는 debug line 으로 제어 스텝마다 한 번 그린다 (draw_hud)."""

    def _cable(self):
        a = self.ctrl.carriage_pos().tolist()
        b = (self.ctrl.hand_pos() + np.array([0, 0, 0.07])).tolist()
        if getattr(self, "_cable_line", None) is None:
            self._cable_line = self.pb.addUserDebugLine(a, b, [0.1, 0.1, 0.1], 3)
        else:
            self.pb.addUserDebugLine(a, b, [0.1, 0.1, 0.1], 3, replaceItemUniqueId=self._cable_line)

    def _realtime_sleep(self):
        if self._wall0 is None or self.sim_steps <= 1:
            self._wall0 = time.time() - self.sim_steps * self.dt
        wait = self._wall0 + self.sim_steps * self.dt - time.time()
        if wait > 0:
            time.sleep(wait)

    def _hud(self, force, speed):
        self._hud_last = (force, speed)          # ClawEnv.step 이 부름. 보상까지 계산한 뒤 draw_hud() 에서 그린다

    def draw_hud(self, done=False, every=3):
        self._cable()
        self._hud_n = getattr(self, "_hud_n", 0) + 1
        force, speed = self._hud_last
        t_used = min(self.sim_steps * self.dt, self.budget)          # 경과 시간 (0초부터 증가, 제한 시간에서 멈춤)
        t_left = self.budget - t_used
        phase = self.phase if (self.target is not None and not self.need_choice) else "-"
        txt = [self.hud_title,
               f"Time: {t_used:4.1f} / {self.budget:.0f} s   (left {t_left:4.1f} s)" + ("   [EPISODE DONE]" if done else ""),
               f"Picked: {int(self.acquired.sum())} / {self.n_obj}   (lost {int(self.lost.sum())})",
               f"Grasp fails: {self.n_miss}   Drops: {self.n_air + self.n_bounce}",
               f"Force: {force:4.1f} N   Speed: {speed:4.2f} m/s",
               f"Reward: {self.episode_return():+.0f} ({self.reward})   Phase: {phase}"]
        old = getattr(self, "_hud_txt", None)
        if old is not None and not done and self._hud_n % every and txt[2:4] == old[2:4] and txt[5] == old[5]:
            return                                # 개수·보상이 바뀌면 바로, 아니면 every 스텝마다
        if not self._hud_ids:                     # 카메라 기준 화면 왼쪽 위에 고정 (뷰 행렬의 오른쪽·위 방향)
            cam = self.pb.getDebugVisualizerCamera()
            V, fwd, dist, tgt = cam[2], np.array(cam[5]), cam[10], np.array(cam[11])
            right, up = np.array([V[0], V[4], V[8]]), np.array([V[1], V[5], V[9]])
            eye = tgt - fwd / np.linalg.norm(fwd) * dist
            base = tgt - right * 1.36 * dist + up * 0.85 * dist
            colors = [[0.75, 0.05, 0.05]] + [[0.05, 0.05, 0.05]] * (len(txt) - 1)

            self._hud_pos = [(eye + (base - up * 0.065 * dist * k - eye) * 0.15).tolist() for k in range(len(txt))]
            self._hud_ids = [self.pb.addUserDebugText(t, self._hud_pos[k], colors[k], 1.8) for k, t in enumerate(txt)]
            self._hud_col = colors
        else:
            for k, t in enumerate(txt):
                if old is None or t != old[k]:
                    self.pb.addUserDebugText(t, self._hud_pos[k], self._hud_col[k], 1.8, replaceItemUniqueId=self._hud_ids[k])
        self._hud_txt = txt


# 한 판 (30초) 환경
class ClawMachineEnv:
    def __init__(self, layout=None, n_objects=(6, 10), budget=BUDGET, occl=0.15, hl_cover=0.7, hl_noise=0.005, reward="R3",
                 obs_noise=0.005, obs_delay=0.05, low_policy=None, render_mode=None, realtime=True):
        self.low = CuboidClawEnv(layout=layout, num_objects=n_objects, obs_noise=obs_noise, obs_delay=obs_delay, occl=occl,
                                 budget=budget, reward=reward, render_mode=render_mode, realtime=realtime)
        if low_policy is None:          # 기본: 튜닝한 규칙
            from baseline import low_rule_policy
            low_policy = low_rule_policy()
        self.low_pol = low_policy
        self.budget, self.hl_noise, self.hl_cover, self.reward = budget, hl_noise, hl_cover, reward
        self.rng = np.random.default_rng(0)
        self.log = []

    def t(self):
        return self.low.sim_steps * self.low.dt

    def close(self):
        self.low.close()

    # 관측
    def geometry(self):
        e = self.low
        idx = np.flatnonzero(e.valid())
        pose = [e._obj_pose(i) for i in idx]
        pos = np.array([q[0] for q in pose]).reshape(-1, 3) + self.rng.normal(0, self.hl_noise, (len(idx), 3))
        dims = np.array([e.objects[i].dims for i in idx]).reshape(-1, 3)
        G = geom(pos, [q[1] for q in pose], dims)
        G["idx"] = idx
        return G

    def obs(self):
        e = self.low
        O = np.zeros((N_MAX, F_OBJ), np.float32)
        Cd = np.zeros((N_MAX, NC, F_CAND), np.float32)
        M = np.zeros((N_MAX, NC), bool)
        hand, binc = e.ctrl.hand_pos()[:2], np.array(e.cfg.bin_center)
        G = self.geometry()
        idx = G["idx"]
        self.G = G
        if len(idx):
            cov = coverage(G)
            vis = cov < self.hl_cover
            pos = G["pos"]
            D = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(len(idx)) * 9
            above = above_count(G)
            BA = cand_block_all(G)
            th = np.arctan2(G["d1"][:, 1], G["d1"][:, 0])
            for r, i in enumerate(idx):
                if not vis[r]:
                    continue
                B = BA[r]
                v = cand_valid(G, r)
                loc = cand_local(G, r)
                bsum = B.sum(1)
                Cd[i] = np.c_[OFFS, loc, np.clip(B / 0.03, 0, 3), np.clip(bsum / 0.03, 0, 6)]
                M[i] = v
                O[i] = [(pos[r, 0] - PIT_C[0]) * 10, (pos[r, 1] - PIT_C[1]) * 10, pos[r, 2] * 10, *(G["ext"][r] * 20),
                        G["h1"][r] * 20, G["h2"][r] * 20, math.sin(2 * th[r]), math.cos(2 * th[r]), G["flat"][r],
                        (D[r] < 0.08).sum() / 4, above[r], cov[r], np.linalg.norm(pos[r, :2] - binc) * 2,
                        np.linalg.norm(pos[r, :2] - hand) * 2, min(e.fails[i], 5) / 2,
                        np.clip(bsum[v].min() / 0.03, 0, 6), np.clip(bsum[CENTER] / 0.03, 0, 6)]
        tl = max(0.0, self.budget - self.t())
        n_vis = int(M.any(1).sum())
        Gl = np.array([tl / 10, min(tl, 4) / 4, n_vis / 10, (hand[0] - PIT_C[0]) * 5, (hand[1] - PIT_C[1]) * 2], np.float32)
        return dict(obj=O, cand=Cd, glob=Gl, mask=M)

    # gym 과 같은 reset / step
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed) + 31_337)
        self.low.reset(seed=seed)
        self.log = []
        return self.obs()

    def choose(self, a):
        i, j = divmod(int(a), NC)
        e = self.low
        e.offset = D_OFF * OFFS[j]
        e.cand = j
        return e.force_target(i)

    def step(self, a):
        e = self.low
        i, j = divmod(int(a), NC)
        assert e.valid()[i], "마스크된 행동"
        s = e.stats
        a0 = dict(succ=s["successes"], miss=e.n_miss, air=e.n_air, bounce=e.n_bounce, t=self.t(), fsum=s["force_sum"], gt=s["grip_time"])
        z = float(e._obj_pose(i)[0][2])
        o = self.choose(a)
        done = False
        while True:
            o, _, term, trunc, _ = e.step(self.low_pol(o, e))
            if term or trunc or e.target is None or self.t() >= self.budget:
                done = True
            if done or e.need_choice:
                break
        dt = min(self.t(), self.budget) - a0["t"]
        ev = dict(k=i, j=j, z=z, succ=s["successes"] - a0["succ"], miss=e.n_miss - a0["miss"],
                  air=e.n_air - a0["air"] + e.n_bounce - a0["bounce"], bounce=e.n_bounce - a0["bounce"], dt=dt,
                  n_left=int(e.valid().sum()), F=(s["force_sum"] - a0["fsum"]) / max(s["grip_time"] - a0["gt"], 1e-9))
        rs, rm, ra = REWARDS[self.reward]
        r = rs * ev["succ"] + rm * ev["miss"] + ra * ev["air"]
        if not e.valid().any():
            done = True
        self.log.append(ev)
        return self.obs(), float(r), done, ev


# 평가 조건
COND = {
    "Main": {},
    "New layout": dict(layout=dict(pit=(0.22, 0.12))),                                         # 길쭉한 통 (학습 16x16cm)
    "Unseen shapes": dict(layout=dict(L=(0.09, 0.11), W=(0.025, 0.035), H=(0.015, 0.025))),     # 더 길고 얇은 직육면체
    "Cubes": dict(layout=dict(L=(0.04, 0.05), W=(0.04, 0.05), H=(0.04, 0.05))),                 # 정육면체에 가까운 비율
    "High density": dict(layout=dict(pit=(0.12, 0.12)), n_objects=(10, 12)),                   # 12x12cm 통에 10~12개
    "Heavy": dict(layout=dict(mass=(0.6, 1.0))),                                                # 학습 0.05~0.6kg
    "Slippery": dict(layout=dict(friction=(0.12, 0.25))),                                       # 학습 0.25~1.0
    "Noisy+occluded": dict(occl=0.4, hl_cover=0.5, hl_noise=0.01, obs_noise=0.01, obs_delay=0.1),
}


def make_env(cond="Main", reward="R3", low_policy=None, render_mode=None, realtime=True, **over) -> ClawMachineEnv:
    kw = dict(COND[cond], **over)
    return ClawMachineEnv(reward=reward, low_policy=low_policy, render_mode=render_mode, realtime=realtime, **kw)


class ClawGymEnv(gym.Env):

    def __init__(self, reward="R3", cond="Main", hl=None):
        self.h = make_env(cond, reward=reward)
        if hl is None:                  # 상위 = 튜닝한 규칙 (가운데 후보, 보고서 실험 1 의 A)
            from baseline import rule_hl
            hl = rule_hl()
        self.hl = hl
        e = self.h.low
        self.observation_space, self.action_space = e.observation_space, e.action_space

    def _status(self):
        e = self.h.low
        done = e.target is None or not e.valid().any()
        trunc = not done and self.h.t() >= self.h.budget
        return done, trunc

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = seed if seed is not None else int(self.np_random.integers(1, 2 ** 30))
        o = self.h.reset(s)
        return self.h.choose(self.hl(o, self.h)), {}

    def step(self, a):
        e = self.h.low
        o, r, term, _, info = e.step(a)
        done, trunc = self._status()
        done = done or term
        if not (done or trunc) and e.need_choice:
            o = self.h.choose(self.hl(self.h.obs(), self.h))
        return o, r, done, trunc, {"succ": float(e.stats["successes"]), "miss": float(e.n_miss), "air": float(e.n_air + e.n_bounce)}

    def close(self):
        self.h.close()
