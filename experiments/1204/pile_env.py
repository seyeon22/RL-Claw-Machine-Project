"""
쌓인 물체를 순서대로 뽑는 환경 (1204 실험).  기존 환경 코드는 수정하지 않고 확장만 한다.

PileLowEnv  : LatencyClawEnv + 물체를 통에 쏟아 실제 물리로 쌓음 + 한 번의 시도가 끝나면 상위 결정을 기다림
PileEnv     : 상위 환경. 행동 = 집을 물체 번호, 한 스텝 = 집기 시도 1회, 제한 시간 budget 초
    보상 = 20*성공 + 2*들어올림(물체당 1회) - 10*낙하 - 힘 비용 - 경과 시간[s]     (기존 보상 식 그대로)
    관측 = dict(obj [N_MAX, F_OBJ], glob [F_GLOB], mask [N_MAX])   물체 위치에는 카메라 잡음 5mm 포함
    물체 순서는 매판 섞이고 네트워크는 물체마다 같은 인코더를 쓰므로 '번호' 로 전략을 외울 수 없다.

난이도 LEVELS: easy(평면, 떨어져 있음) / medium(한 층, 빽빽) / hard(여러 층) / mixed(여러 층 + 여러 모양·무게·마찰)
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import math
import os
import sys

import numpy as np
import pybullet as p

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
for _p in (EXP, os.path.join(EXP, "latency_1127")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.latency_env import LatencyClawEnv  # noqa: E402
import claw_env  # noqa: E402
from claw_controller import PALETTE, ObjectSpec, SceneConfig  # noqa: E402
from claw_env import PHASES  # noqa: E402,F401

N_MAX = 14
F_OBJ, F_GLOB = 13, 5
PIT_C = (0.50, -0.14)

# pit = 통 안쪽 크기 (x, y) [m]
LEVELS = {
    "easy": dict(pit=None),
    "medium": dict(pit=(0.26, 0.26), layers=1),
    "hard": dict(pit=(0.11, 0.11)),
    "mixed": dict(pit=(0.13, 0.13), shapes=("sphere", "cube", "box"), size=(0.04, 0.06), mass=(0.05, 0.6),
                  friction=(0.25, 1.0)),
}
BASE_LAYOUT = dict(pit=(0.11, 0.11), layers=None, shapes=("sphere",), size=(0.05, 0.05), mass=(0.3, 0.3),
                   friction=(0.5, 0.5))


@dataclasses.dataclass
class PileScene(SceneConfig):
    layout: dict = None
    claw: int = -1          # 집게 body id (물체를 쏟는 동안만 집게와의 충돌을 끈다)


_orig_spawn = claw_env.spawn_objects


def _spawn(pb, rng, n, cfg, random_yaw=True):
    """cfg 가 PileScene 이면 쌓아서 생성, 아니면 원래 함수 (기존 실험에는 영향 없음)."""
    if not isinstance(cfg, PileScene):
        return _orig_spawn(pb, rng, n, cfg, random_yaw)
    L = cfg.layout
    objs = []
    if L["pit"] is None:
        from claw_controller import sample_positions
        pts = [np.array([*q, 0.03]) for q in sample_positions(rng, n, cfg)]
    else:
        wx, wy = L["pit"]
        hx, hy = wx / 2 - 0.032, wy / 2 - 0.032
        if L.get("layers") == 1:       # 한 층에 빽빽하게: 간격 6cm 이상
            pts = []
            while len(pts) < n:
                pts = []
                for _ in range(400):
                    q = np.array([PIT_C[0] + rng.uniform(-hx, hx), PIT_C[1] + rng.uniform(-hy, hy), 0.03])
                    if all(np.linalg.norm(q[:2] - r[:2]) > 0.060 for r in pts):
                        pts.append(q)
                        if len(pts) == n:
                            break
        else:
            pts = []                   # 통 위에서 겹치지 않는 가장 낮은 높이에 놓고 떨어뜨린다
            for _ in range(n):
                q = np.array([PIT_C[0] + rng.uniform(-hx, hx), PIT_C[1] + rng.uniform(-hy, hy), 0.05])
                while any(np.linalg.norm(q - r) < L["size"][1] * (1.15 if L["shapes"] == ("sphere",) else 1.7) for r in pts):
                    q[2] += 0.01
                pts.append(q)
    for i, q in enumerate(pts):
        size, mass, fric = (float(rng.uniform(*L[k])) for k in ("size", "mass", "friction"))
        shape = L["shapes"][int(rng.integers(len(L["shapes"])))]
        color = PALETTE[i % len(PALETTE)]
        yaw = float(rng.uniform(-math.pi / 4, math.pi / 4))
        if shape == "sphere":
            col = pb.createCollisionShape(p.GEOM_SPHERE, radius=size / 2)
            vis = pb.createVisualShape(p.GEOM_SPHERE, radius=size / 2, rgbaColor=color)
        elif shape == "cyl":
            col = pb.createCollisionShape(p.GEOM_CYLINDER, radius=size / 2, height=size * 1.2)
            vis = pb.createVisualShape(p.GEOM_CYLINDER, radius=size / 2, length=size * 1.2, rgbaColor=color)
        else:
            h = np.array([size / 2] * 3)
            if shape == "box":
                h = h * np.array([0.8, 0.8, 1.3])
            col = pb.createCollisionShape(p.GEOM_BOX, halfExtents=h.tolist())
            vis = pb.createVisualShape(p.GEOM_BOX, halfExtents=h.tolist(), rgbaColor=color)
        b = pb.createMultiBody(mass, col, vis, q.tolist(), p.getQuaternionFromEuler([0, 0, yaw]))
        pb.changeDynamics(b, -1, lateralFriction=fric, spinningFriction=0.001,
                          rollingFriction=cfg.rolling_friction if shape in ("sphere", "cyl") else 1e-4, restitution=0.1)
        objs.append(ObjectSpec(b, size, mass, fric, np.array(q), color, {"box": "cube"}.get(shape, shape)))
    if L["pit"] is not None:           # 쌓여서 멈출 때까지. 집게는 계속 더미 위에 있으므로 그동안만 충돌을 끈다
        links = range(-1, pb.getNumJoints(cfg.claw))
        for o in objs:
            for j in links:
                pb.setCollisionFilterPair(cfg.claw, o.body_id, j, -1, 0)
        for k in range(600):
            pb.stepSimulation()
            if k > 60 and k % 20 == 0 and all(np.linalg.norm(pb.getBaseVelocity(o.body_id)[0]) < 0.01 for o in objs):
                break
        for o in objs:
            for j in links:
                pb.setCollisionFilterPair(cfg.claw, o.body_id, j, -1, 1)
    return objs


claw_env.spawn_objects = _spawn


class PileLowEnv(LatencyClawEnv):
    def __init__(self, layout=None, **kw):
        self.need_choice = False
        super().__init__(max_attempts_per_object=10 ** 6, max_steps_per_object=10 ** 6, **kw)
        self.walls = []
        self.home = np.array([*PIT_C, self.travel_z])          # 천장에 매달려 더미 바로 위에서 시작 (실제 인형뽑기처럼)
        for name in ("getBasePositionAndOrientation", "getLinkState", "setJointMotorControl2", "getContactPoints",
                     "stepSimulation", "getBaseVelocity", "getJointState"):      # BulletClient 의 속성 조회 비용 제거
            setattr(self.pb, name, functools.partial(getattr(p, name), physicsClientId=self.pb._client))
        self.pb.setPhysicsEngineParameter(numSolverIterations=20)      # 기본 50. 성공률 차이 없이 약 1.4배 빠름
        self.set_layout(layout or {})

    def set_layout(self, layout: dict):
        L = dict(BASE_LAYOUT, **layout)
        base = {f.name: getattr(self.cfg, f.name) for f in dataclasses.fields(SceneConfig)}
        self.cfg = PileScene(**base, layout=L, claw=self.ctrl.body)
        for w in self.walls:
            self.pb.removeBody(w)
        self.walls = []
        if L["pit"] is None:
            return
        hx, hy, t, h = L["pit"][0] / 2, L["pit"][1] / 2, 0.01, 0.10
        for ox, oy, ax, ay in ((hx + t, 0, t, hy + 2 * t), (-hx - t, 0, t, hy + 2 * t), (0, hy + t, hx, t), (0, -hy - t, hx, t)):
            col = self.pb.createCollisionShape(p.GEOM_BOX, halfExtents=[ax, ay, h / 2])
            vis = self.pb.createVisualShape(p.GEOM_BOX, halfExtents=[ax, ay, h / 2], rgbaColor=[0.6, 0.7, 0.9, 0.35])
            w = self.pb.createMultiBody(0, col, vis, [PIT_C[0] + ox, PIT_C[1] + oy, h / 2])
            for j in range(-1, self.pb.getNumJoints(self.ctrl.body)):     # 벽은 물체만 막는다 (집게는 통과)
                self.pb.setCollisionFilterPair(self.ctrl.body, w, j, -1, 0)
            self.walls.append(w)

    def reset(self, seed=None, options=None):
        self.need_choice = False
        self.rising = False
        out = super().reset(seed=seed, options=options)
        for o in self.objects:         # 멈춘 물체는 건드릴 때까지 계산을 쉰다
            self.pb.changeDynamics(o.body_id, -1, activationState=p.ACTIVATION_STATE_ENABLE_SLEEPING)
        self.force_cost = 0.0
        self.n_miss = self.n_air = 0
        self.need_choice = True
        return out

    def valid(self):
        return ~(self.acquired | self.lost)

    def _select_target(self):
        if not self.valid().any():
            return None
        self.need_choice = True
        return int(np.flatnonzero(self.valid())[0])      # 임시 목표. 상위 정책이 곧 바꾼다

    def force_target(self, k: int):
        self.need_choice = False
        self.target = int(k)
        self._set_phase("APPROACH")
        self._hist.appendleft(self._frame())
        return self._stacked()

    def _substep(self, force, speed, ev):
        if self.need_choice:
            return
        c = self.ctrl
        # 실제 인형뽑기처럼: 수직으로 맨 위까지 올라간 다음에만 수평 이동한다 (실패 후 더미를 옆으로 쓸고 가지 않음)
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
        # 조준(위치 오차 포함)은 맨 위에서 끝내고 수직으로만 내려간다
        if self.phase == "DESCEND" and c.cmd_pos[2] > self.travel_z - 0.02 \
                and np.linalg.norm(c.cmd_pos[:2] - self.grasp_pos[:2]) > 5e-4:
            self.sim_steps += 1
            c.move_step([self.grasp_pos[0], self.grasp_pos[1], self.travel_z], self.grasp_yaw, speed)
            self.pb.stepSimulation()
            self._record_pos()
            return
        self.rising = False
        super()._substep(force, speed, ev)

    def _fail_current(self, ev, count_drop):
        if count_drop and self._obj_pose(self.target)[0][2] > self.lift_z0 + 0.05:
            self.n_air += 1           # 들어 올린 뒤 떨어뜨림 = 운반 중 낙하
        else:
            self.n_miss += 1          # 들어 올리기 전에 놓침 / 내려가다 막힘 = 집기 실패
        super()._fail_current(ev, count_drop)

    def step(self, action):
        g0 = self.stats["grip_time"]
        out = super().step(action)
        frac = (self.stats["grip_time"] - g0) / (self.frame_skip * self.dt)
        self.force_cost += self.lambda_force * (self.last_force / self.f_max) ** 2 * frac
        return out


# ---------------------------------------------------------------------------------------------- 상위 환경
PRONG_R = 0.066       # 내려갈 때 집게 발이 지나는 반지름 (열린 발의 평균)


def blocked(pos, size, yaw=None):
    """물체 i 를 잡으러 내려갈 때 발 4개(±x, ±y)가 다른 물체에 얼마나 막히나. 0 = 트여 있음, 값이 클수록 막힘."""
    n = len(pos)
    out = np.zeros(n)
    th = np.zeros(n) if yaw is None else yaw
    for i in range(n):
        for k in range(4):
            a = th[i] + k * math.pi / 2
            foot = pos[i, :2] + PRONG_R * np.array([math.cos(a), math.sin(a)])
            d = np.linalg.norm(pos[:, :2] - foot, axis=1)
            over = np.clip(size / 2 + 0.012 - d, 0, None) / 0.03                       # 수평으로 겹치는 정도
            high = np.clip((pos[:, 2] + size / 2 - (pos[i, 2] - 0.01)) / 0.05, 0, 1.5)   # 발 끝보다 위로 올라온 정도
            b = over * high
            b[i] = 0
            out[i] += b.max()
    return out


class PileEnv:
    def __init__(self, low_spec, low_kwargs, layout=None, n_objects=(6, 10), budget=16.0, hl_noise=0.005, randomize=None,
                 layout_mix=None):
        from common.policies import build_policy
        kw = dict(low_kwargs)
        kw.pop("env", None)
        kw.pop("num_objects", None)
        self.low = PileLowEnv(layout=layout, num_objects=tuple(n_objects), **kw)
        self.low_pol = build_policy(low_spec)
        self.budget, self.hl_noise = budget, hl_noise
        self.randomize, self.layout_mix = randomize, layout_mix     # domain randomization (매판 설정을 뽑는 함수 이름 / 목록)
        self.rng = np.random.default_rng(0)

    def t(self):
        return self.low.sim_steps * self.low.dt

    def close(self):
        self.low.close()

    # ---------------------------------------------------------------- 관측
    def obs(self):
        e = self.low
        v = e.valid()
        O, M = np.zeros((N_MAX, F_OBJ), np.float32), np.zeros(N_MAX, bool)
        hand, binc = e.ctrl.hand_pos()[:2], np.array(e.cfg.bin_center)
        idx = np.flatnonzero(v)
        if len(idx):
            pose = [e._obj_pose(i) for i in idx]
            pos = np.array([q[0] for q in pose]) + self.rng.normal(0, self.hl_noise, (len(idx), 3))
            size = np.array([e.objects[i].size for i in idx])
            cube = np.array([e.objects[i].shape == "cube" for i in idx], float)
            yaw = np.array([claw_env.cube_grasp_yaw(q[1]) if c else 0.0 for q, c in zip(pose, cube)])
            R22 = np.array([abs(p.getMatrixFromQuaternion(q[1])[8]) if c else 1.0 for q, c in zip(pose, cube)])
            D = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(len(idx)) * 9
            dxy = np.linalg.norm(pos[:, None, :2] - pos[None, :, :2], axis=-1)
            above = ((dxy < 0.05) & (pos[None, :, 2] - pos[:, None, 2] > 0.02)).sum(1)      # 나를 덮고 있는 물체 수
            bl = blocked(pos, size, yaw)
            O[idx] = np.c_[(pos[:, 0] - PIT_C[0]) * 10, (pos[:, 1] - PIT_C[1]) * 10, pos[:, 2] * 10,
                           (size - 0.05) * 50, cube, np.sin(2 * yaw), R22, (D < 0.075).sum(1) / 4, above, bl,
                           np.linalg.norm(pos[:, :2] - binc, axis=1) * 2, np.linalg.norm(pos[:, :2] - hand, axis=1) * 2,
                           np.minimum(e.fails[idx], 5) / 2]
            M[idx] = True
        tl = max(0.0, self.budget - self.t())
        G = np.array([tl / 10, min(tl, 4) / 4, len(idx) / 10, (hand[0] - PIT_C[0]) * 5, (hand[1] - PIT_C[1]) * 2], np.float32)
        return dict(obj=O, glob=G, mask=M)

    # ---------------------------------------------------------------- gym 과 같은 reset / step
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed) + 31_337)
        if self.layout_mix:
            self.low.set_layout(self.layout_mix[int(self.rng.integers(len(self.layout_mix)))])
        self.low.reset(seed=seed)
        self.log = []
        return self.obs()

    def step(self, k: int):
        e = self.low
        assert e.valid()[k], "마스크된 행동"
        s = e.stats
        a0 = dict(succ=s["successes"], lift=s["lifts"], drop=s["drops"], miss=e.n_miss, air=e.n_air, fc=e.force_cost, t=self.t())
        z = float(e._obj_pose(k)[0][2])
        o = e.force_target(k)
        done = False
        while True:
            o, _, term, trunc, _ = e.step(self.low_pol(o, e))
            if term or trunc or e.target is None or self.t() >= self.budget:
                done = True
            if done or e.need_choice:
                break
        dt = min(self.t(), self.budget) - a0["t"]
        ev = dict(k=int(k), z=z, succ=s["successes"] - a0["succ"], lift=s["lifts"] - a0["lift"], drop=s["drops"] - a0["drop"],
                  miss=e.n_miss - a0["miss"], air=e.n_air - a0["air"], force=e.force_cost - a0["fc"], dt=dt, n_left=int(e.valid().sum()))
        r = 20 * ev["succ"] + 2 * ev["lift"] - 10 * ev["drop"] - ev["force"] - dt
        if not e.valid().any():
            done = True
        self.log.append(ev)
        return self.obs(), float(r), done, ev

    # ---------------------------------------------------------------- 시뮬레이터 되감기 (Lookahead 용, 결정 시점에서만)
    ENV_KEYS = ("acquired", "lifted", "lost", "fails", "steps", "stats", "pushes", "carry_steps", "push_active", "target", "phase",
                "phase_steps", "stall_steps", "sim_steps", "need_choice", "rising", "force_cost", "n_miss", "n_air", "last_force",
                "last_speed", "_hist", "_buf", "_buf_target", "_prev_meas", "_v_hat", "last_push_step", "seg_len", "grasp_yaw",
                "grasp_errs", "grasp_err0s", "delay_log", "rel0_meas", "last_meas", "grasp_adj", "cur_delay_steps")
    CTRL_KEYS = ("cmd_pos", "cmd_yaw", "cmd_vel", "cmd_at_target", "gripper_closed", "grip_force_cmd")

    def save(self):
        e = self.low
        return dict(sid=e.pb.saveState(), env={k: copy.deepcopy(getattr(e, k)) for k in self.ENV_KEYS if hasattr(e, k)},
                    ctrl={k: copy.deepcopy(getattr(e.ctrl, k)) for k in self.CTRL_KEYS},
                    rngs=(copy.deepcopy(e.np_random.bit_generator.state), copy.deepcopy(e.obs_rng.bit_generator.state),
                          copy.deepcopy(self.rng.bit_generator.state)), log=list(self.log))

    def restore(self, st, noise_seed=None):
        """noise_seed 를 주면 앞으로의 충격·위치 오차를 새로 뽑는다 (탐색이 실제 미래 잡음을 훔쳐보지 않게)."""
        e = self.low
        e.pb.restoreState(stateId=st["sid"])
        for o in e.objects:            # restoreState 는 '쉬는 중' 상태를 되돌리지 않는다 -> 깨우지 않으면 물체가 공중에 굳는다
            e.pb.changeDynamics(o.body_id, -1, activationState=p.ACTIVATION_STATE_WAKE_UP)
        for k, v in st["env"].items():
            setattr(e, k, copy.deepcopy(v))
        for k, v in st["ctrl"].items():
            setattr(e.ctrl, k, copy.deepcopy(v))
        e.ctrl._joint_targets(e.ctrl.cmd_pos, e.ctrl.cmd_yaw)
        e.ctrl.release()
        e.np_random.bit_generator.state, e.obs_rng.bit_generator.state, self.rng.bit_generator.state = st["rngs"]
        self.log = list(st["log"])
        if noise_seed is not None:
            e._np_random = np.random.default_rng(noise_seed)
            e.obs_rng = np.random.default_rng(noise_seed + 1)
            self.rng = np.random.default_rng(noise_seed + 2)

    def free(self, st):
        self.low.pb.removeState(st["sid"])
