"""
experiments/common/select_env.py
================================
계층형 확장 (latency_1127 실험 3): '어떤 물체를 먼저 집을지' 를 상위 정책이 고른다.

- 하위 환경 SelectLowEnv : LatencyClawEnv 와 같지만 물체 5개가 각각 정해진 종류 (질량·마찰·점수) 를 가진다.
      물체 k = 종류 k (위치는 매판 무작위). 한 번 시도가 끝나면 (획득 / 낙하 / 실패) 상위 결정을 기다린다.
- 상위 환경 SelectClawEnv (gym.Env, 행동 Discrete(5)) :
      한 스텝 = '물체 k 를 한 번 시도'. 하위 정책 (SAC-Grasp: 위치 보정 + 힘·속도, 또는 규칙 + servo) 이
      그 물체 시도가 끝날 때까지 집게를 움직인다.
      제한 시간 budget 초 안에 모든 물체를 다 집을 수 없다 -> 무엇을 먼저 집을지가 의미 있는 결정
      물체 점수는 매판 1~5 중 무작위 (같은 시드면 같은 점수). 난이도(질량·마찰)는 종류마다 고정
      보상 = score_scale x 점수 (획득) - drop_pen (낙하) - 1 x 경과 시간[s] - invalid_pen (이미 끝난 물체 선택)
      관측 (5 x 6 + 3) : 물체마다 [남아있음, 점수/5, 집게 기준 dx, dy, 배출구까지 거리, 실패 횟수/3] + [남은 시간 비율, 집게 x, y]
      (물체 종류 = 슬롯 번호이므로 종류는 관측에 따로 넣지 않는다. 질량·마찰 수치는 주지 않음 -> 난이도는 경험으로 배워야 함)
"""

from __future__ import annotations

import dataclasses

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .latency_env import LatencyClawEnv

# (이름, 질량 kg, 마찰, 기본 점수[쓰지 않음: 점수는 매판 무작위])   튜닝 시드에서 잰 1회 성공률 ~ 1.0 / 0.9 / 0.8 / 0.6 / 0.5
TYPES = [
    ("A light/grippy", 0.10, 0.90, 1.0),
    ("B mid/medium", 0.45, 0.40, 1.0),
    ("C mid/slippery", 0.45, 0.35, 1.0),
    ("D mid/very slippery", 0.45, 0.30, 1.0),
    ("E heavy/slippery", 0.60, 0.35, 1.0),
]
SCORE_LEVELS = (1, 2, 3, 4, 5)
FEAT = 6


class SelectLowEnv(LatencyClawEnv):
    def __init__(self, types=None, **kw):
        kw.pop("num_objects", None)
        self.types = list(types or TYPES)
        self.hl_mode = True
        self.need_choice = False
        super().__init__(num_objects=len(self.types), **kw)

    def reset(self, seed=None, options=None):
        self.need_choice = False
        obs, info = super().reset(seed=seed, options=options)
        for k, (_, m, f, _) in enumerate(self.types):
            o = self.objects[k]
            self.pb.changeDynamics(o.body_id, -1, mass=m, lateralFriction=f)
            self.objects[k] = dataclasses.replace(o, mass=m, friction=f)
        self.need_choice = True        # 첫 물체도 상위 정책이 고른다
        return obs, info

    def _select_target(self):
        cands = [i for i in range(len(self.objects)) if not (self.acquired[i] or self.lost[i])]
        if not cands:
            return None
        if self.hl_mode:
            self.need_choice = True
        return super()._select_target()     # 임시 목표 (상위 정책이 곧 바꾼다)

    def _substep(self, force, speed, ev):
        if self.hl_mode and self.need_choice:
            return                            # 결정 대기 중: 시뮬레이션 정지 (시간은 sim_steps 로만 셈)
        super()._substep(force, speed, ev)

    def force_target(self, k: int):
        self.need_choice = False
        self.target = int(k)
        self._set_phase("APPROACH")
        if self.po:                            # 새 목표 기준 관측 프레임
            self._hist.appendleft(self._frame())
            return self._stacked()
        return self._obs()

    def valid(self):
        return ~(self.acquired | self.lost)


class SelectClawEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, low_spec: dict = None, low_kwargs: dict = None, budget: float = 8.0,
                 score_scale: float = 10.0, drop_pen: float = 5.0, invalid_pen: float = 2.0, types=None,
                 random_scores: bool = True):
        super().__init__()
        from .policies import build_policy
        self.low = SelectLowEnv(types=types, **(low_kwargs or {}))
        self.low_spec = low_spec
        self.low_pol = build_policy(low_spec)
        self.budget, self.score_scale, self.drop_pen, self.invalid_pen = budget, score_scale, drop_pen, invalid_pen
        self.n = len(self.low.types)
        self.random_scores = random_scores
        self.scores = np.array([t[3] for t in self.low.types], dtype=float)
        self.action_space = spaces.Discrete(self.n)
        self.observation_space = spaces.Box(-5, 5, shape=(self.n * FEAT + 3,), dtype=np.float32)

    # ------------------------------------------------------------------
    def t(self):
        return self.low.sim_steps * self.low.dt

    def _obs(self):
        e = self.low
        hand = e.ctrl.hand_pos()[:2]
        bin_xy = np.array(e.cfg.bin_center)
        v = e.valid()
        rows = []
        for k in range(self.n):
            p = e._obj_pose(k)[0][:2]
            rows += [float(v[k]), self.scores[k] / 5.0 * float(v[k]), *(p - hand) * (2.0 if v[k] else 0.0),
                     float(np.linalg.norm(p - bin_xy)) * (2.0 if v[k] else 0.0), e.fails[k] / 3.0]
        rows += [max(0.0, 1 - self.t() / self.budget), hand[0], hand[1]]
        return np.clip(np.array(rows, dtype=np.float32), -5, 5)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.low_obs, _ = self.low.reset(seed=seed)
        if self.random_scores:     # 물리 RNG 와 별도 (같은 시드면 정책과 상관없이 같은 점수)
            rs = np.random.default_rng(None if seed is None else int(seed) + 777_777)
            self.scores = rs.choice(SCORE_LEVELS, self.n).astype(float)
        self.ep = dict(max_score=float(self.scores.sum()), score=0.0, acquired=0, drops=0, invalid=0, choices=[], acquired_types=[])
        return self._obs(), {}

    def step(self, action):
        e = self.low
        k = int(action)
        r = 0.0
        v = e.valid()
        if not v[k]:
            r -= self.invalid_pen
            self.ep["invalid"] += 1
            cands = np.flatnonzero(v)
            hand = e.ctrl.hand_pos()[:2]
            k = int(min(cands, key=lambda i: np.linalg.norm(e._obj_pose(i)[0][:2] - hand)))
        self.ep["choices"].append(k)
        acq0, drops0, t0 = e.acquired.copy(), e.stats["drops"], self.t()
        obs = e.force_target(k)
        done = False
        while True:
            obs, _, term, trunc, info = e.step(self.low_pol(obs, e))
            if term or trunc or e.target is None:
                done = True
                break
            if self.t() >= self.budget:
                done = True
                break
            if e.need_choice:
                break
        new = e.acquired & ~acq0
        gained = float(self.scores[new].sum())
        nd = e.stats["drops"] - drops0
        dt = min(self.t(), self.budget) - t0
        r += self.score_scale * gained - self.drop_pen * nd - dt
        self.ep["score"] += gained
        self.ep["acquired"] += int(new.sum())
        self.ep["drops"] += nd
        self.ep["acquired_types"] += list(np.flatnonzero(new))
        if not e.valid().any():
            done = True
        info = dict(self.ep, time=self.t(), k=k)
        return self._obs(), float(r), done, False, info

    def close(self):
        self.low.close()


# ---------------------------------------------------------------- 규칙 기반 상위 정책
def hl_rule(name: str, p_succ=None, t_att=None):
    """상위 규칙. obs 는 SelectClawEnv._obs 형식. 반환 = 물체 번호.
    nearest : 가장 가까운 물체 (원래 기계)      score : 점수가 높은 물체부터
    random  : 무작위                            value : 점수 x 성공확률 / (예상 시간) 이 큰 물체 (사전에 잰 통계를 쓰는 엔지니어 규칙)"""
    rng = np.random.default_rng(0)

    def act(obs, env: SelectClawEnv):
        o = np.asarray(obs).reshape(-1)
        n = env.n
        F = FEAT
        v = o[0:n * F:F] > 0.5
        dist = np.hypot(o[2:n * F:F], o[3:n * F:F]) / 2.0
        cands = np.flatnonzero(v)
        if name == "nearest":
            return int(cands[np.argmin(dist[cands])])
        if name == "score":
            return int(cands[np.argmax(env.scores[cands] - 1e-3 * dist[cands])])
        if name == "random":
            return int(rng.choice(cands))
        if name == "value":
            T_rem = env.budget - env.t()
            ps, ts = np.asarray(p_succ), np.asarray(t_att)
            tt = ts[cands] + dist[cands] / 0.8                      # 시도 시간 + 이동 시간 (빈 집게 ~0.8m/s)
            val = env.scores[cands] * env.score_scale * ps[cands] - env.drop_pen * (1 - ps[cands]) - tt
            val = np.where(tt <= T_rem + 0.5, val / tt, val / tt - 100)   # 남은 시간 안에 못 끝내면 뒤로
            return int(cands[np.argmax(val)])
        raise ValueError(name)
    return act
