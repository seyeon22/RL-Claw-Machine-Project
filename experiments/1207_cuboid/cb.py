"""1207_cuboid 공통: 복잡하게 쌓인 직육면체에서 '어디를 집을지(상위)' 와 '힘·속도(하위)' 를 학습한다.

기존 코드(claw_env, common/*, 1204 pile_env, 1206_adaptive ca)는 고치지 않고 확장만 한다.

환경 (계획서 2절)
- 직육면체 6~10개. 길이 5~9cm, 너비 3~5cm, 높이 2~4cm, 질량 0.05~0.6kg, 마찰 0.25~1.0 (물체마다 무작위, 정책에는 주지 않음)
- 통(16x16cm) 위에서 무작위 방향으로 떨어뜨려 실제 물리로 쌓는다 (다층 적재, 서로 막고 기대고 가린다)
- 집게: 4발, 회전 없음(yaw = 0 고정), 수직 하강. 힘 1~10N, 최대 가속도 12 m/s², 속도 0.05~1.0 m/s
- 관측: 위치 잡음 5mm, 지연 50ms, 가려짐(하위: 카메라 시선 가림 + 15% 측정 누락 / 상위: 위가 70% 이상 덮인 물체는 안 보임)
- 제한 시간 30초, 제어 주기 0.1초 (최대 300 스텝). Probing 없음. 외부 충격 없음 (계획서 환경 표에 없음)

행동
- 상위 a^H = (i, Δx, Δy): 물체 i 와 3x3 집기 후보 j (Δ ∈ {−1.5, 0, +1.5} cm, 월드 x·y = 집게 축). a = i*9 + j
  마스크: 획득/잃어버린 물체, 위가 덮여 안 보이는 물체, 집는 점이 물체 윗면 밖(가장자리 5mm 안쪽 기준)인 후보
- 하위 a^L = (F, v): 집게 힘·이동 속도 (연속)

보상 (R3 = 제안 방식): +20 성공, −10 집기 실패(들어 올리기 전에 놓침·하강 중 막힘), −5 운반 중 낙하(들어 올린 뒤 떨어뜨림·배출구에서 튕겨 나감)
"""
from __future__ import annotations

import json
import math
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "1206_adaptive"))
import ca  # noqa: E402   (1206, 1204, common 경로도 함께 잡힌다)
from ca import C  # noqa: E402
import pybullet as p  # noqa: E402

import claw_env  # noqa: E402
import pile_env  # noqa: E402
from claw_controller import PALETTE, ObjectSpec  # noqa: E402
from pile_env import PIT_C, PileEnv, PileScene  # noqa: E402

PH_ALL = ("APPROACH", "DESCEND", "CLOSE", "LIFT", "TRANSPORT", "LOWER", "RELEASE")
GAMMA = 0.997                  # 0.1초 스텝. 유효 지평 1/(1-γ) ≈ 333 스텝 = 33초 ≈ 한 판(30초)
BUDGET = 30.0
D_OFF = 0.015                  # 3x3 후보 간격 [m]
OFFS = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float)     # j = 0..8, 가운데 = 4
CENTER = 4
NC = len(OFFS)
N_MAX = 14
F_OBJ, F_CAND, F_GLOB = 19, 9, 5
EXTRA = 8                      # 하위 프레임에 붙이는 정보: 목표 물체 축 정렬 반크기 3, 긴 축 방향 2, 고른 오프셋 2, 남은 시간 1
FRAME = ca.FRAME + EXTRA       # 41

REWARDS = {   # (성공, 집기 실패, 낙하)
    "R1": (20.0, 0.0, 0.0),
    "R2": (20.0, -10.0, 0.0),
    "R3": (20.0, -10.0, -5.0),
    "R4": (20.0, -5.0, -5.0),
}

# 직육면체 적재. dims = (길이, 너비, 높이) 범위
CUBOID = dict(pit=(0.16, 0.16), L=(0.05, 0.09), W=(0.03, 0.05), H=(0.02, 0.04), mass=(0.05, 0.6), friction=(0.25, 1.0))


# ============================================================================================ 쌓기
_prev_spawn = claw_env.spawn_objects            # = pile_env._spawn (구·큐브용)


def _rand_quat(rng):
    q = rng.normal(size=4)
    return (q / np.linalg.norm(q)).tolist()


def spawn(pb, rng, n, cfg, random_yaw=True):
    L = cfg.layout if isinstance(cfg, PileScene) else None
    if not (L and L.get("cuboid")):
        return _prev_spawn(pb, rng, n, cfg, random_yaw)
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
    links = range(-1, pb.getNumJoints(cfg.claw))      # 쌓이는 동안만 집게와의 충돌을 끈다 (집게는 더미 위에 있음)
    for o in objs:
        for j in links:
            pb.setCollisionFilterPair(cfg.claw, o.body_id, j, -1, 0)
    for k in range(1200):
        pb.stepSimulation()
        if k > 120 and k % 20 == 0 and all(np.linalg.norm(pb.getBaseVelocity(o.body_id)[0]) < 0.01 and
                                           np.linalg.norm(pb.getBaseVelocity(o.body_id)[1]) < 0.1 for o in objs):
            break
    for o in objs:
        for j in links:
            pb.setCollisionFilterPair(cfg.claw, o.body_id, j, -1, 1)
    return objs


claw_env.spawn_objects = spawn


# ============================================================================================ 기하 (관측 가능한 값만으로 계산)
COT = 1.0 / math.tan(0.32)          # 열린 발의 기울기 (발 회전축: 머리 아래 3cm, 중심에서 5cm)
PRONG_PTS = np.array([(r, t) for r in (0.055, 0.065, 0.075, 0.085) for t in (-0.011, 0.0, 0.011)])     # (반지름, 접선) 발 위의 점
PRONG_DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], float)


def geom(pos, quats, dims):
    """pos [n,3] (측정값), quats, dims [n,3] -> dict. 발자국(윗면 투영)은 수평 성분이 큰 두 축으로 만든 직사각형."""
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


def inside(G, k, xy, margin=0.0):
    """점들 xy [...,2] 가 물체 k 의 발자국 안인가 (margin 만큼 넓힘)"""
    r = xy - G["pos"][k, :2]
    return (np.abs(r @ G["d1"][k]) <= G["h1"][k] + margin) & (np.abs(r @ G["d2"][k]) <= G["h2"][k] + margin)


def _inside_all(G, xy, margin=0.0):
    """xy [..., 2] 가 물체 k 마다 발자국 안인가 -> [..., n]"""
    r = xy[..., None, :] - G["pos"][:, :2]
    u = np.abs(np.einsum("...kc,kc->...k", r, G["d1"]))
    v = np.abs(np.einsum("...kc,kc->...k", r, G["d2"]))
    return (u <= G["h1"] + margin) & (v <= G["h2"] + margin)


def coverage(G):
    """물체마다 윗면이 더 높은 물체에 덮인 비율 (3x3 점 표본)"""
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
    """물체 중심 위로 더 높은 물체의 발자국이 몇 개 겹치나"""
    n = len(G["pos"])
    ins = _inside_all(G, G["pos"][:, :2])                                           # [i, k]
    hi = G["pos"][None, :, 2] > G["pos"][:, None, 2] + 0.01
    np.fill_diagonal(hi, False)
    return (ins & hi).sum(1) if n else np.zeros(0)


def cand_block_all(G):
    """물체마다 후보 9개 x 발 4개가 무엇에(이웃 또는 자기 자신) 걸리는 깊이 [m] -> [n, 9, 4]
    발 위의 점 높이 = 물체 중심 + 0.09 − (r − 0.05)·cot(0.32). 그 점이 어떤 물체 발자국 안이고 그 물체 윗면이 더 높으면 막힘."""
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


def cand_block(G, i):
    return cand_block_all(G)[i]


def cand_local(G, i):
    """후보 집는 점의 물체 좌표 (u/h1, v/h2)"""
    r = D_OFF * OFFS
    return np.c_[r @ G["d1"][i] / G["h1"][i], r @ G["d2"][i] / G["h2"][i]]


def cand_valid(G, i, margin=0.005):
    r = D_OFF * OFFS
    v = (np.abs(r @ G["d1"][i]) <= G["h1"][i] - margin) & (np.abs(r @ G["d2"][i]) <= G["h2"][i] - margin)
    v[CENTER] = True
    return v


# ============================================================================================ 하위 환경
class CuboidLowEnv(ca.AdaptLowEnv):
    """AdaptLowEnv(부분 관측·가려짐) + 직육면체 + 고른 집기 오프셋 + 실패 유형별 계수 + 단계별 시간 기록."""

    def _init_cuboid(self, occl=None):
        from gymnasium import spaces
        self._init_adapt(occl=occl)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(FRAME * self.history,), dtype=np.float32)
        self.offset = np.zeros(2)
        self.cand = CENTER
        self.r_succ, self.r_miss, self.r_air = REWARDS["R3"]
        self.r_success = self.r_lift = self.p_drop = self.lambda_force = self.lambda_time = 0.0    # 기존 보상 항은 끄고 아래에서 계산

    def set_reward(self, name):
        self.r_succ, self.r_miss, self.r_air = REWARDS[name]

    def reset(self, seed=None, options=None):
        self.ph_time = {k: 0.0 for k in PH_ALL}
        self._ph_t0 = 0
        self.n_bounce = 0
        self.offset = np.zeros(2)
        self.cand = CENTER
        self.att_log = []
        return super().reset(seed=seed, options=options)

    # ---- 오프셋: 조준(위치 오차 포함)이 끝나면 고른 후보만큼 옮겨서 내려간다
    def _set_phase(self, name):
        if hasattr(self, "ph_time") and getattr(self, "phase", None) in self.ph_time:
            self.ph_time[self.phase] += (self.sim_steps - self._ph_t0) * self.dt
        self._ph_t0 = getattr(self, "sim_steps", 0)
        if name == "DESCEND" and self.target is not None:
            self.grasp_pos = np.array(self.grasp_pos, float) + np.array([*self.offset, 0.0])
        super()._set_phase(name)

    def phase_times(self):
        t = dict(self.ph_time)
        if self.target is not None and self.phase in t:
            t[self.phase] += (self.sim_steps - self._ph_t0) * self.dt
        return t

    def _substep(self, force, speed, ev):
        if self.phase == "RELEASE" and self.target is not None and self.phase_steps == 60 and not self.acquired[self.target]:
            self.n_bounce += 1          # 배출구에서 튕겨 나감 (다음 서브스텝에 실패 처리됨) -> 낙하로 센다
        super()._substep(force, speed, ev)

    def step(self, action):
        s0 = (self.stats["successes"], self.n_miss, self.n_air + self.n_bounce)
        o, _, term, trunc, info = super().step(action)
        ds, dm, da = self.stats["successes"] - s0[0], self.n_miss - s0[1], self.n_air + self.n_bounce - s0[2]
        r = self.r_succ * ds + self.r_miss * dm + self.r_air * da
        info.update(ds=ds, dm=dm, da=da)
        return o, float(r), term, trunc, info

    # ---- 관측: 프레임마다 목표 물체의 크기·방향·고른 오프셋 7차원 + 남은 시간
    def _frame(self):
        f = super()._frame()
        x = np.zeros(EXTRA, np.float32)
        if self.target is not None:
            o = self.objects[self.target]
            pos, q = self._obj_pose(self.target)
            G = geom(np.array([pos]), [q], o.dims[None])
            th = math.atan2(G["d1"][0, 1], G["d1"][0, 0])
            x[:7] = [*(G["ext"][0] * 20), math.sin(2 * th), math.cos(2 * th), *self.offset / D_OFF]
        x[7] = max(0.0, self.budget - self.sim_steps * self.dt) / BUDGET
        return np.concatenate([f, x]).astype(np.float32)


# ============================================================================================ 상위 환경
class CuboidEnv(PileEnv):
    """PileEnv 와 같은 흐름. 행동 = i*9 + j, 보상 = 20·성공 − 10·집기 실패 − 5·낙하 (계수는 reward 로 바꿈)."""

    def setup(self, occl=0.15, hl_cover=0.7, reward="R3"):
        self.low.__class__ = CuboidLowEnv
        self.low._init_cuboid(occl=dict(p=occl) if occl is not None else None)
        self.low.budget = self.budget
        self.hl_cover = hl_cover
        self.reward = reward
        self.low.set_reward(reward)
        return self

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

    def reset(self, seed=None):
        self.n_att = 0
        return super().reset(seed)

    def choose(self, a):
        """상위 결정을 저차원 환경에 반영 -> 하위 관측"""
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
        ev["lift"] = ev["drop"] = 0
        ev["force"] = 0.0
        rs, rm, ra = REWARDS[self.reward]
        r = rs * ev["succ"] + rm * ev["miss"] + ra * ev["air"]
        if not e.valid().any():
            done = True
        self.log.append(ev)
        return self.obs(), float(r), done, ev


def make_env(level=None, low_over=None, n_objects=(6, 10), budget=BUDGET, occl=0.15, hl_cover=0.7, hl_noise=0.005, reward="R3",
             history=1):
    """level: CUBOID 를 덮어쓸 dict. low_over: 저차원 환경 설정 덮어쓰기 (obs_delay, obs_noise, ...)"""
    L = dict(CUBOID, cuboid=True, **(level or {}))
    kw = C.tasks.low_kwargs(push_prob=0.0, history=history, **(low_over or {}))
    env = CuboidEnv.__new__(CuboidEnv)
    PileEnv.__init__(env, ca.LOW_RULE, kw, layout=L, n_objects=tuple(n_objects), budget=budget, hl_noise=hl_noise)
    return env.setup(occl=occl, hl_cover=hl_cover, reward=reward)


# ============================================================================================ 상위 정책
def _choose_obj(o, score_obj, cand_choice):
    M = o["mask"]
    alive = M.any(1)
    s = np.where(alive, score_obj, -1e9)
    i = int(np.argmax(s))
    return i * NC + int(cand_choice[i])


def rule_hl(w, mode="center", sel=None):
    """규칙 기반 상위 정책.
    mode="center": 가운데 후보만 (모델 A)
    mode="geo"   : 막힘 + w_off·|오프셋| + w_edge·가장자리 근접 이 가장 작은 후보 (모델 B, 기하학적 최적 위치)
    물체 점수 = −w_block·(고른 후보의 막힘) − w_above·덮은 물체 수 − w_cov·덮인 비율 + w_z·높이 − w_dbin·배출구 거리 − w_fails·실패 수"""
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


W_DEFAULT = dict(block=1.0, above=1.0, cov=1.0, z=0.3, dbin=0.3, fails=0.5, off=0.3, edge=0.0)


def build_hl(spec):
    k = spec["kind"]
    if k == "rule":
        return rule_hl(spec["w"], spec.get("mode", "center"))
    if k == "net":
        import hl_rl
        return hl_rl.load_policy(spec)
    if k == "random_cand":       # 예비 실험: 물체는 규칙, 후보는 무작위
        base = rule_hl(spec["w"], "center")
        rng = np.random.default_rng(spec.get("seed", 0))

        def act(o, env=None):
            i = base(o) // NC
            return i * NC + int(rng.choice(np.flatnonzero(o["mask"][i])))
        return act
    raise ValueError(k)


# ============================================================================================ 하위 정책
def _sb3(spec):
    algo = spec.get("algo", "sac")
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(spec["path"], device="cpu")
        mem = {}

        def act(obs, env):
            k = id(env)
            start = k not in mem or env.steps < mem[k][1]
            a, h = model.predict(obs, state=None if start else mem[k][0], episode_start=np.array([start]), deterministic=True)
            mem[k] = (h, env.steps)
            return a
        return act
    from stable_baselines3 import PPO, SAC
    model = {"sac": SAC, "ppo": PPO}[algo].load(spec["path"], device="cpu")
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


def build_low(spec):
    if spec["kind"] == "sb3":
        return _sb3(spec)
    return ca.build(spec)


def fixed(F, speeds=None):
    return ca.fixed(F, speeds or ca.SP0)


# ============================================================================================ 평가 조건 (실험 4)
COND = {
    "Main": {},
    "New layout": dict(level=dict(pit=(0.22, 0.12))),                                         # 길쭉한 통: 처음 보는 배치 모양
    "Unseen shapes": dict(level=dict(L=(0.09, 0.11), W=(0.025, 0.035), H=(0.015, 0.025))),     # 더 길고 얇은 직육면체 (학습 범위 밖)
    "Cubes": dict(level=dict(L=(0.04, 0.05), W=(0.04, 0.05), H=(0.04, 0.05))),                 # 정육면체에 가까운 비율
    "High density": dict(level=dict(pit=(0.12, 0.12)), n_objects=(10, 12)),
    "Heavy": dict(level=dict(mass=(0.6, 1.0))),
    "Slippery": dict(level=dict(friction=(0.12, 0.25))),
    "Noisy+occluded": dict(occl=0.4, hl_cover=0.5, hl_noise=0.01, low_over=dict(obs_noise=0.01, obs_delay=0.1)),
}


# ============================================================================================ 실행
_LP, _HP = {}, {}


def get_env(c):
    """판마다 새 PyBullet 세계 (1206_adaptive 와 같은 이유: 세계를 재사용하면 같은 시드라도 결과가 달라짐)."""
    k = json.dumps(c["low"], sort_keys=True)
    if k not in _LP:
        _LP[k] = build_low(c["low"])
    env = make_env(**{a: b for a, b in c.items() if a != "low"})
    env.low_pol = _LP[k]
    return env


def get_hl(spec):
    k = json.dumps(spec, sort_keys=True)
    if k not in _HP:
        _HP[k] = build_hl(spec)
    return _HP[k]


def episode(env, pol, seed):
    o = env.reset(int(seed))
    n0 = env.low.n_obj
    ret, d = 0.0, False
    while not d:
        o, r, d, ev = env.step(pol(o, env))
        ret += r
    L, e = env.log, env.low
    s = {k: float(sum(x[k] for x in L)) for k in ("succ", "miss", "air", "bounce", "dt")}
    st = e.stats
    s.update(seed=int(seed), ret=ret, n_obj=n0, attempts=len(L), frac=s["succ"] / n0, cleared=float(s["succ"] == n0),
             lost=int(e.lost.sum()), t_end=env.t(), grip_time=st["grip_time"], force_sum=st["force_sum"],
             off_frac=float(np.mean([x["j"] != CENTER for x in L])) if L else 0.0,
             cands=" ".join(str(x["j"]) for x in L), ok=" ".join(str(x["succ"]) for x in L),
             cum_t=" ".join(f"{t:.2f}" for t in np.cumsum([x["dt"] for x in L])))
    for k, v in e.phase_times().items():
        s[f"t_{k}"] = v
    if e.occl is not None:
        s["hidden"] = e.n_hidden / max(e.n_frames, 1)
    return s


def _work(a):
    label, hl, c, seeds = a
    import torch
    torch.set_num_threads(1)
    pol = get_hl(hl)
    out = []
    for s in seeds:
        env = get_env(c)
        out.append(dict(episode(env, pol, s), label=label))
        env.close()
    return out


def evaluate(jobs, cache, procs=None, chunk=5):
    """jobs: [(label, 상위 spec, env cfg(low 포함), seeds)]   끝난 (label, seed) 는 캐시에서 건너뛴다."""
    procs = procs or int(os.environ.get("NPROC", 18))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    old = pd.read_json(cache, lines=True) if os.path.exists(cache) and os.path.getsize(cache) else pd.DataFrame()
    done = set(zip(old.label, old.seed)) if len(old) else set()
    T = []
    for lab, hl, c, seeds in jobs:
        s = [int(x) for x in seeds if (lab, int(x)) not in done]
        T += [(lab, hl, c, s[i:i + chunk]) for i in range(0, len(s), chunk)]
    rows = []
    if T:
        print(f"evaluate: {len(T)} chunks -> {os.path.basename(cache)}", flush=True)
        with get_context("fork").Pool(procs) as pool:
            for i, E in enumerate(pool.imap_unordered(_work, T)):
                rows += E
                with open(cache, "a") as f:
                    f.write("".join(json.dumps(x) + "\n" for x in E))
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(T)}", flush=True)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    return df[df.label.isin({j[0] for j in jobs})].reset_index(drop=True)


# ============================================================================================ 통계
def load(d):
    d = C.split(d)
    d[["policy", "cond"]] = d.name.str.split("|", expand=True)
    return d


def summarize(d, by=("policy", "cond")):
    rows = []
    for k, g in d.groupby(list(by)):
        att = max(g.attempts.sum(), 1)
        lo, hi = C.boot_mean(g.pivot_table(index="ts", columns="seed", values="succ"))
        s = g.groupby("ts").succ.mean()
        r = dict(zip(by, k), picks=g.succ.mean(), picks_lo=lo, picks_hi=hi, seed_sd=s.std(), frac=g.frac.mean(), cleared=g.cleared.mean(),
                 miss_rate=g.miss.sum() / att, drop_rate=g.air.sum() / att, succ_rate=g.succ.sum() / att,
                 time_per_pick=g.dt.sum() / max(g.succ.sum(), 1), attempts=g.attempts.mean(), ret=g.ret.mean(),
                 grip_F=g.force_sum.sum() / max(g.grip_time.sum(), 1e-9), off_frac=g.off_frac.mean(), lost=g.lost.mean(),
                 seeds=len(s), n=len(g))
        for ph in PH_ALL:
            r[f"t_{ph}"] = g[f"t_{ph}"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def diffs(d, pairs, conds, vals=("succ",)):
    R = []
    for c in conds:
        for a, b in pairs:
            for val in vals:
                A, B = C.mat(d, f"{a}|{c}", val), C.mat(d, f"{b}|{c}", val)
                if len(A) and len(B):
                    R.append((c, a, b, val, *C.boot_diff(A, B)))
    D = pd.DataFrame(R, columns="cond A B val A_mean B_mean diff lo hi".split())
    D["sig"] = np.where((D.lo > 0) | (D.hi < 0), "O", "")
    return D


# ============================================================================================ 경로·시드
MODELS = os.path.join(HERE, "models")
RES = os.path.join(HERE, "results")
SEEDS = range(10000, 10300)          # 최종 평가 300판 (모든 정책·조건 공통)
TUNE_SEEDS = range(200, 400)
TUNE2_SEEDS = range(400, 600)
VAL_SEEDS = range(700, 900)          # 실험 간 선택(상위 정책, 하위 알고리즘)용 검증 배치


def js(path):
    return json.load(open(path)) if os.path.exists(path) else None
