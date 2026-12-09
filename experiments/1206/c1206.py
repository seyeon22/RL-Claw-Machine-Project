"""1206 공통: 1204 의 환경·규칙·학습 코드를 그대로 가져다 쓰고(수정하지 않음), 여기서는 확장만 한다.

- 관측 모드 (실험 1): partial(1204 그대로) / clean(잡음 없음) / geometry(정확한 위치·방향·접촉·접근성) / full(geometry + 질량·마찰)
- 평가 (공용): 1204 run.episode 에 힘·시간 지표를 덧붙이고, (label, seed) 캐시로 병렬 평가
- 통계: 같은 평가 배치끼리 짝지은 차이의 bootstrap 95% CI (학습 시드와 평가 배치를 함께 다시 뽑음)
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(os.path.dirname(HERE), "1204")
for _p in (HERE, B4):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pybullet as p  # noqa: E402

import pile_env  # noqa: E402
import rl  # noqa: E402
import run as run4  # noqa: E402
import tasks  # noqa: E402
from pile_env import PIT_C, PileEnv, blocked  # noqa: E402

_make_env4 = tasks.make_env

SEEDS = range(10000, 10100)                 # 1204 와 같은 최종 평가 배치
W = json.load(open(os.path.join(B4, "heuristic.json")))["w"]
HEUR = dict(kind="rule", name="heuristic", w=W)
LOW_SAC = {s: os.path.join(B4, "exp3_ablation", "models", f"low_sac_s{s}.zip") for s in (0, 1, 2)}
A2C_HP = dict(json.load(open(os.path.join(B4, "chosen_hp.json")))["a2c"], n=1)     # 1204 의 a2c_n1 과 같은 설정

# ------------------------------------------------------------------------------------------- 관측 모드
F_BASE = pile_env.F_OBJ                      # 13
F_GEO = F_BASE + 16
F_FULL = F_GEO + 3
F_OF = dict(partial=F_BASE, clean=F_BASE, geometry=F_GEO, full=F_FULL)


class PileEnvObs(PileEnv):
    """PileEnv 와 물리·보상·행동이 완전히 같고 관측만 다르다."""
    obs_mode = "partial"

    def obs(self):
        if self.obs_mode in ("partial", "clean"):
            return super().obs()
        return self._obs_rich(self.obs_mode == "full")

    def _obs_rich(self, phys):
        e = self.low
        v = e.valid()
        O, M = np.zeros((pile_env.N_MAX, F_OF[self.obs_mode]), np.float32), np.zeros(pile_env.N_MAX, bool)
        hand, binc = e.ctrl.hand_pos()[:2], np.array(e.cfg.bin_center)
        idx = np.flatnonzero(v)
        if len(idx):
            pose = [e._obj_pose(i) for i in idx]
            pos = np.array([q[0] for q in pose])                      # 정확한 위치 (잡음 없음)
            size = np.array([e.objects[i].size for i in idx])
            cube = np.array([e.objects[i].shape == "cube" for i in idx], float)
            yaw = np.array([pile_env.claw_env.cube_grasp_yaw(q[1]) if c else 0.0 for q, c in zip(pose, cube)])
            Rm = np.array([np.array(p.getMatrixFromQuaternion(q[1])).reshape(3, 3) for q in pose])
            up = Rm[:, :, 2]                                          # 물체 z 축의 방향
            R22 = np.where(cube > 0, np.abs(up[:, 2]), 1.0)
            D = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(len(idx)) * 9
            dxy = np.linalg.norm(pos[:, None, :2] - pos[None, :, :2], axis=-1)
            above = ((dxy < 0.05) & (pos[None, :, 2] - pos[:, None, 2] > 0.02)).sum(1)
            bl = blocked(pos, size, yaw)
            base = np.c_[(pos[:, 0] - PIT_C[0]) * 10, (pos[:, 1] - PIT_C[1]) * 10, pos[:, 2] * 10, (size - 0.05) * 50, cube,
                         np.sin(2 * yaw), R22, (D < 0.075).sum(1) / 4, above, bl, np.linalg.norm(pos[:, :2] - binc, axis=1) * 2,
                         np.linalg.norm(pos[:, :2] - hand, axis=1) * 2, np.minimum(e.fails[idx], 5) / 2]
            # --- 기하: 실제 외곽 상자(AABB), 방향, 접촉, 접근성
            bodies = [e.objects[i].body_id for i in idx]
            bid2k = {b: k for k, b in enumerate(bodies)}
            walls = set(e.walls)
            aabb = np.array([np.r_[e.pb.getAABB(b)[0], e.pb.getAABB(b)[1]] for b in bodies])
            ext, bot, top = aabb[:, 3:] - aabb[:, :3], aabb[:, 2], aabb[:, 5]
            con = np.zeros((len(idx), 6))      # 물체 접촉 수, 위에서 누르는 물체 수, 위에서 누르는 힘, 받치는 물체 수, 바닥 접촉, 벽 접촉
            for k, b in enumerate(bodies):
                seen_up, seen_dn, seen = set(), set(), set()
                for c in e.pb.getContactPoints(bodyA=b):
                    ob, nf, nz = c[2], c[9], c[7][2]      # 상대 body, 법선력, 법선(B->A) 의 z
                    if ob in bid2k:
                        seen.add(ob)
                        if pos[bid2k[ob], 2] > pos[k, 2] + 0.01:
                            seen_up.add(ob)
                            con[k, 2] += nf
                        elif pos[bid2k[ob], 2] < pos[k, 2] - 0.01:
                            seen_dn.add(ob)
                    elif ob in walls:
                        con[k, 5] = 1
                    elif nz > 0.5:
                        con[k, 4] = 1
                con[k, 0], con[k, 1], con[k, 3] = len(seen), len(seen_up), len(seen_dn)
            r_pr = pile_env.PRONG_R + 0.03
            near = (dxy < r_pr) & ~np.eye(len(idx), dtype=bool)
            higher = (near & (top[None, :] > top[:, None] + 0.005)).sum(1)                  # 집게 발 반경 안에서 나보다 높은 물체 수
            margin = np.array([top[k] - (top[near[k]].max() if near[k].any() else bot.min()) for k in range(len(idx))])
            geo = np.c_[ext * 20, bot * 10, top * 10, up, con[:, :2], con[:, 2] / 5, con[:, 3:], higher, margin * 20]
            cols = [base, geo]
            if phys:
                m = np.array([e.objects[i].mass for i in idx])
                mu = np.array([e.objects[i].friction for i in idx])
                cols.append(np.c_[m / 0.3, mu / 0.5, np.clip(m / mu, 0, 8) / 0.6])
            O[idx] = np.concatenate(cols, 1)
            M[idx] = True
        tl = max(0.0, self.budget - self.t())
        G = np.array([tl / 10, min(tl, 4) / 4, len(idx) / 10, (hand[0] - PIT_C[0]) * 5, (hand[1] - PIT_C[1]) * 2], np.float32)
        return dict(obj=O, glob=G, mask=M)


def make_env(obs="partial", **kw):
    """tasks.make_env 와 같고 obs 모드만 추가. clean 은 잡음 0, geometry/full 은 클래스만 바꾼다."""
    if obs == "clean":
        kw["hl_noise"] = 0.0
    env = _make_env4(**kw)
    if obs != "partial":
        env.__class__ = PileEnvObs
        env.obs_mode = obs
    return env


@contextlib.contextmanager
def f_obj(n):
    """rl.Net / rl.Data 는 모듈 전역 F_OBJ 로 크기를 정한다 -> 잠시 바꿔서 만든다."""
    old = rl.F_OBJ
    rl.F_OBJ = n
    try:
        yield
    finally:
        rl.F_OBJ = old


def load_net(path):
    import torch
    sd = torch.load(path, map_location="cpu")
    with f_obj(sd["enc.0.weight"].shape[1] - pile_env.F_GLOB):
        net = rl.Net()
    net.load_state_dict(sd)
    net.eval()

    def act(o, env=None):
        with torch.no_grad():
            return int(net(rl.batch([o]))[0].argmax(-1))
    return act


# ------------------------------------------------------------------------------------------- 평가
_E, _P = {}, {}


def get_env(cfg):
    k = json.dumps(cfg, sort_keys=True, default=list)
    if k not in _E:
        for old in _E.values():
            old.close()
        _E.clear()
        _E[k] = make_env(**{a: (tuple(b) if a == "n_objects" else b) for a, b in cfg.items()})
    return _E[k]


def get_policy(spec):
    if spec["kind"] == "netx":
        k = spec["path"]
        if k not in _P:
            _P[k] = load_net(spec["path"])
        return _P[k]
    return run4.get_policy(spec)


def episode(env, pol, seed):
    s = run4.episode(env, pol, seed)
    st = env.low.stats
    s.update(grip_time=st["grip_time"], force_sum=st["force_sum"], pushes=st["pushes"])
    return s


def _work(a):
    label, spec, cfg, seeds = a
    import torch
    torch.set_num_threads(1)
    env, pol = get_env(cfg), get_policy(spec)
    return [dict(episode(env, pol, s), label=label) for s in seeds]


def evaluate(jobs, cache=None, procs=None, chunk=10):
    """jobs: [(label, policy spec, env cfg, seeds)]   끝난 (label, seed) 는 캐시에서 건너뛴다."""
    procs = procs or int(os.environ.get("NPROC", 18))
    old = pd.read_json(cache, lines=True) if cache and os.path.exists(cache) and os.path.getsize(cache) else pd.DataFrame()
    done = set(zip(old.label, old.seed)) if len(old) else set()
    tasks_ = []
    for lab, spec, cfg, seeds in jobs:
        s = [int(x) for x in seeds if (lab, int(x)) not in done]
        tasks_ += [(lab, spec, cfg, s[i:i + chunk]) for i in range(0, len(s), chunk)]
    rows = []
    if tasks_:
        print(f"evaluate: {len(tasks_)} chunks", flush=True)
        with get_context("fork").Pool(procs) as pool:
            for r in pool.imap_unordered(_work, tasks_):
                rows += r
                if cache:
                    with open(cache, "a") as f:
                        f.write("".join(json.dumps(x) + "\n" for x in r))
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    return df[df.label.isin({j[0] for j in jobs})].reset_index(drop=True)


# ------------------------------------------------------------------------------------------- 통계
def split(d):
    d = d.copy()
    d[["name", "ts"]] = d.label.str.rsplit("@", n=1, expand=True)
    return d


def mat(d, name, val="ret"):
    """행 = 학습 시드, 열 = 평가 배치"""
    return d[d.name == name].pivot_table(index="ts", columns="seed", values=val).sort_index(axis=1)


def boot_mean(A, n=4000, seed=0):
    r = np.random.default_rng(seed)
    A = A.values
    out = [A[r.integers(len(A), size=len(A))][:, r.integers(A.shape[1], size=A.shape[1])].mean() for _ in range(n)]
    return np.percentile(out, [2.5, 97.5])


def boot_diff(A, B, n=4000, seed=0):
    """같은 평가 배치끼리 짝지은 A - B. -> (A 평균, B 평균, 차이, lo, hi)"""
    r = np.random.default_rng(seed)
    c = A.columns.intersection(B.columns)
    a, b = A[c].values, B[c].values
    out = np.empty(n)
    for i in range(n):
        j = r.integers(len(c), size=len(c))
        out[i] = a[r.integers(len(a), size=len(a))][:, j].mean() - b[r.integers(len(b), size=len(b))][:, j].mean()
    return a.mean(), b.mean(), a.mean() - b.mean(), *np.percentile(out, [2.5, 97.5])


def summarize(d, by=("name",)):
    d = split(d) if "name" not in d else d
    rows = []
    for k, g in d.groupby(list(by)):
        s = g.groupby("ts").ret.mean()
        lo, hi = boot_mean(g.pivot_table(index="ts", columns="seed", values="ret"))
        att = g.attempts.sum()
        rows.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), ret=s.mean(), seed_sd=s.std(), lo=lo, hi=hi,
                         picks=g.succ.mean(), frac=g.frac.mean(), succ_rate=g.succ.sum() / att, miss_rate=g.miss.sum() / att,
                         drop_rate=g.air.sum() / att, drops=g["drop"].mean(), force=g.force.mean(), attempts=g.attempts.mean(),
                         time=g.dt.mean(), seeds=len(s), n=len(g),
                         **({} if "grip_time" not in g else dict(
                             grip_F=g.force_sum.sum() / max(g.grip_time.sum(), 1e-9),
                             grip_per_succ=g.grip_time.sum() / max(g.succ.sum(), 1),
                             time_per_succ=g.dt.sum() / max(g.succ.sum(), 1)))))
    return pd.DataFrame(rows)
