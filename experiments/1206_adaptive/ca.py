"""1206_adaptive 공통: 물리 특성(질량·마찰)을 알려주지 않고, 집게-물체 상호작용을 관측해 적응하는 운반 제어.

1204/1206 의 환경·규칙·학습 코드는 고치지 않고 가져다 쓴다. 여기서는 하위 운반 환경(PileLowEnv)에 옵션만 덧붙인다.
옵션을 모두 끄면 물리·관측이 1206 실험 2 와 완전히 같다 (check_same.py 로 확인).

AdaptLowEnv 옵션 (adapt=dict(...))
- probe=dict(F, v, T) : 초기 들어올림(Probing). CLOSE 와 LIFT 의 처음 T 초 동안은 정책의 행동 대신 힘 F[N]·속도 v[m/s] 로 고정한다.
      이 구간의 힘 비용과 시간도 그대로 리턴에 들어간다.
- feat="probe" : Probing 구간에서 '관측된' 반응을 요약한 6차원을 관측 끝에 붙인다 (Probing 이 끝난 뒤부터 값이 들어감)
      [끝남, 처짐, 평균 흔들림, 최대 흔들림, 집게 벌림 변화, 접촉 비율]
      물체 위치는 카메라 측정값(잡음 5mm, 지연)만 쓰고, 지연은 집게 속도 x 지연으로 보정한다. 집게 벌림은 엔코더 값.
  feat="phys"  : 실제 [질량, 마찰, 질량/마찰] 3차원 (SAC-Full 참고 모델 전용. 실제 기계에서는 알 수 없음)
- occl=dict(p=0.15) : 가림. 카메라(통 앞 위쪽)와 물체 사이를 다른 물체가 가리거나 확률 p 로 측정이 빠지면 마지막으로 본 위치를 계속 준다
- shock_mix=True : 매판 충격 확률 U(0.5,1)·최대 세기 U(25,50) (1206 Randomized SAC 학습 분포와 같음)
history (low_over) : 최근 프레임 수. 기본 4 (기존 SAC). History SAC 는 8. 각 프레임에는 직전 명령 힘·속도가 들어 있다.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
B6 = os.path.join(EXP, "1206")
sys.path.insert(0, B6)
import c1206 as C  # noqa: E402   (1204 경로도 함께 잡힌다)
import pile_env  # noqa: E402
from claw_env import CARRY_PHASES, PHASES  # noqa: E402
from common.policies import build_policy  # noqa: E402
from common.po_policies import _encode  # noqa: E402
from baseline import schedule_policy  # noqa: E402
from pile_env import LEVELS, PIT_C, PileLowEnv  # noqa: E402

M0 = LEVELS["mixed"]
SP0 = C.tasks.RULE["speeds"]                      # 기본 속도 (Tuned rule 과 같음)
SP_SLOW = dict(SP0, lift_v0=0.2, lift_v1=0.5)      # 1204 후보의 '들기 느리게'
SP_SLOW2 = dict(SP0, v_descend=0.4, lift_v0=0.2, lift_v1=0.5, trans_v0=0.4, v_transport=0.6)
LOW_RULE = json.load(open(os.path.join(C.B4, "low_rule.json")))["spec"]        # Tuned rule = 기본 속도 + 8N
OLD_SAC = C.tasks.OLD_SAC                                                       # partial_obs_1126 history_s0 (4프레임)
FRAME = 33
PO = dict(hand_v=slice(3, 6), obj_p=slice(6, 9), rel=slice(9, 12), contact=13, dvec=slice(14, 17), dnorm=17, phase=slice(18, 25),
          slip=slice(28, 31), slip_norm=31)
N_FEAT = {None: 0, "probe": 6, "phys": 3}
CAM = np.array([PIT_C[0] + 0.55, PIT_C[1], 0.40])          # 가림 판정용 카메라 (통 앞쪽 위)


# ============================================================================================ 환경
class AdaptLowEnv(PileLowEnv):
    def _init_adapt(self, probe=None, feat=None, occl=None, shock_mix=False):
        from gymnasium import spaces
        self.probe, self.feat, self.occl, self.shock_mix = probe, feat, occl, shock_mix
        base = FRAME * self.history
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(base + N_FEAT[feat],), dtype=np.float32)
        self.pf, self.ptrue = np.zeros(6, np.float32), np.zeros(5)
        self._pc, self._pl, self._pdone, self._open_c = [], [], False, None
        self._psub = 0
        self.occl_rng = np.random.default_rng(0)
        self._seen = None
        self.n_frames = self.n_hidden = 0

    # ------------------------------------------------------------------ reset / step
    def reset(self, seed=None, options=None):
        if seed is not None:
            if self.shock_mix:           # 1206 train_dr_sac.py 와 같은 방식
                r = np.random.default_rng(int(seed) + 7)
                self.push_prob = float(r.uniform(0.5, 1.0))
                self.push_accel = (10.0, float(r.uniform(25.0, 50.0)))
            self.occl_rng = np.random.default_rng(int(seed) + 424_242)
        self._seen = None
        self.n_frames = self.n_hidden = 0
        return super().reset(seed=seed, options=options)

    def probing(self):
        if self.probe is None or self.target is None:
            return False
        return self.phase == "CLOSE" or (self.phase == "LIFT" and self.phase_steps * self.dt < self.probe["T"])

    def _substep(self, force, speed, ev):
        if self.probing():
            force, speed = self.probe["F"], self.probe["v"]
            self._psub += 1
        super()._substep(force, speed, ev)

    def step(self, action):
        self._psub = 0
        o, r, term, trunc, info = super().step(action)
        if self._psub:                   # 힘 비용은 정책이 낸 힘이 아니라 실제로 쓴 Probing 힘으로
            lf, Fp, frac = self.last_force, self.probe["F"], self._psub / self.frame_skip
            d = self.lambda_force * ((Fp / self.f_max) ** 2 - (lf / self.f_max) ** 2) * frac
            self.force_cost += d
            r -= d
            self.stats["force_sum"] += (Fp - lf) * self._psub * self.dt
        return o, r, term, trunc, info

    # ------------------------------------------------------------------ 관측
    def _stacked(self):
        parts = list(self._hist)
        if self.feat == "probe":
            parts.append(self.pf)
        elif self.feat == "phys":
            if self.target is None:
                parts.append(np.zeros(3, np.float32))
            else:
                o = self.objects[self.target]
                parts.append(np.array([o.mass / 0.5, o.friction / 0.5, min(o.mass / o.friction, 6.0) / 1.5], np.float32))
        return np.concatenate(parts).astype(np.float32)

    def _set_phase(self, name):
        if name in ("APPROACH", "CLOSE") and hasattr(self, "pf"):
            self.pf, self.ptrue = np.zeros(6, np.float32), np.zeros(5)
            self._pc, self._pl, self._pdone, self._open_c = [], [], False, None
        super()._set_phase(name)

    def _frame(self):
        f = super()._frame()
        if self.target is not None and self.probe is not None and not self._pdone and self.last_meas is not None:
            c = self.ctrl
            gc = c.grasp_center()
            rel = self.last_meas - gc + c.hand_vel() * self.obs_delay        # 측정값 (지연 보정)
            rel_t = self._obj_pose(self.target)[0] - gc                       # 실제 값 (분석용, 관측에 넣지 않음)
            if self.phase == "CLOSE":
                self._pc.append((rel, rel_t))
                self._open_c = c.opening()
            elif self.probing():
                self._pl.append((rel, rel_t, c.opening(), f[PO["contact"]]))
            elif self.phase in CARRY_PHASES:
                self._finish_probe()
        return f

    def _finish_probe(self):
        self._pdone = True
        if not self._pl:
            return
        R = np.array([x[0] for x in self._pl])
        Rt = np.array([x[1] for x in self._pl])
        b = np.mean([x[0] for x in self._pc], 0) if self._pc else R[0]
        bt = np.mean([x[1] for x in self._pc], 0) if self._pc else Rt[0]
        oc = self._open_c if self._open_c is not None else self._pl[0][2]
        d, dt_ = np.linalg.norm(R - b, axis=1), np.linalg.norm(Rt - bt, axis=1)
        dop = self._pl[-1][2] - oc
        con = float(np.mean([x[3] for x in self._pl]))
        self.pf = np.clip(np.array([1.0, (b[2] - R[:, 2].mean()) * 20, d.mean() * 20, d.max() * 20, dop * 10, con]), -5, 5).astype(np.float32)
        self.ptrue = np.array([(bt[2] - Rt[:, 2].mean()) * 20, dt_.mean() * 20, dt_.max() * 20, dop * 10, con])

    # ------------------------------------------------------------------ 가림
    def _visible(self):
        if self.occl_rng.random() < self.occl.get("p", 0.15):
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

    def _measure(self, update_state=None):
        z = super()._measure(update_state)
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


def upgrade(env, **adapt):
    env.low.__class__ = AdaptLowEnv
    env.low._init_adapt(**adapt)
    return env


# ============================================================================================ 정책
def probe_rule(F_lo, F_hi, key, th, sp_lo=None, sp_hi=None, score=None):
    """Probing 규칙: Probing 이 끝나면 관측된 반응 pf[key] 가 th 를 넘을 때만 '힘 F_hi + 느린 속도', 아니면 '힘 F_lo + 기본 속도'.
    key="score" 는 측정 특성 5개의 로지스틱 위험 점수 (pilot 의 튜닝 시드 데이터로 맞춘 고정 식)."""
    lo, hi = schedule_policy(**(sp_lo or SP0)), schedule_policy(**(sp_hi or SP0))
    if key == "score":
        m_, s_, w_ = (np.asarray(score[k]) for k in ("mean", "sd", "w"))
        stat = lambda pf: 1 / (1 + np.exp(-(((pf[1:6] - m_) / s_) @ w_ + score["b"])))  # noqa: E731
    else:
        ki = ["done", "sag", "dev", "dmax", "dopen", "contact"].index(key)
        stat = lambda pf: pf[ki]  # noqa: E731

    def act(obs, env):
        risky = env.pf[0] > 0 and stat(env.pf) > th
        a = (hi if risky else lo)(obs, env)
        v = env.v_min + (float(a[-1]) + 1) / 2 * (env.v_max - env.v_min)
        return _encode(env, F_hi if risky else F_lo, v)
    return act


def table_rule(table, bin_dt=None):
    """SAC 모방 규칙: 단계별 (bin_dt 를 주면 단계 x 단계 경과 시간별) 평균 힘·속도를 그대로 재생."""
    tab = {k: np.asarray(v, float) for k, v in table.items()}

    def act(obs, env):
        ph = env.phase if env.target is not None else "APPROACH"
        x = tab.get(ph, tab.get("APPROACH"))
        if x.ndim == 2:
            x = x[min(int(env.phase_steps * env.dt / bin_dt), len(x) - 1)]
        return _encode(env, x[0], x[1])
    return act


def sac_ablation(path, means, hist, pmean=None):
    """과거 물체 반응 정보 제거: 과거 프레임(2번째~)의 물체 관련 값(상대 위치, 접촉, 미끄러짐)을 '그 프레임 단계의 평균값' 으로 바꾸고
    물체 위치·배출구 벡터도 거기에 맞게 옮긴다. Probing 특성은 평균값으로 바꾼다. 현재 프레임은 그대로."""
    from stable_baselines3 import SAC
    model = SAC.load(path, device="cpu")
    M = {k: np.asarray(v, np.float32) for k, v in means.items()}

    def act(obs, env):
        o = np.array(obs, np.float32)
        binp = np.array([*env.cfg.bin_center, env.cfg.bin_wall_h])
        for k in range(1, hist):
            f = o[k * FRAME:(k + 1) * FRAME]
            ph = f[PO["phase"]]
            if ph.max() < 0.5:
                continue
            m = M[PHASES[int(ph.argmax())]]
            rel_old = f[PO["rel"]].copy()
            f[PO["rel"]], f[PO["contact"]], f[PO["slip"]], f[PO["slip_norm"]] = m[0:3], m[3], m[4:7], m[7]
            f[PO["obj_p"]] = f[PO["obj_p"]] - (rel_old - m[0:3]) / 10
            f[PO["dvec"]] = binp - f[PO["obj_p"]]
            f[PO["dnorm"]] = np.linalg.norm(f[PO["dvec"]])
        if pmean is not None and o[hist * FRAME] > 0.5:
            o[hist * FRAME + 1:hist * FRAME + 6] = pmean
        return model.predict(o, deterministic=True)[0]
    return act


def build(spec):
    k = spec["kind"]
    if k == "probe_rule":
        return probe_rule(**{a: spec[a] for a in ("F_lo", "F_hi", "key", "th", "sp_lo", "sp_hi", "score") if a in spec})
    if k == "table":
        return table_rule(spec["table"], spec.get("bin_dt"))
    if k == "sac_abl":
        return sac_ablation(spec["path"], spec["means"], spec["hist"], spec.get("pmean"))
    return build_policy(spec)


# ============================================================================================ 평가 환경
DR = [dict(M0), dict(M0, mass=(0.4, 1.0)), dict(M0, friction=(0.12, 0.4)), dict(M0, mass=(0.05, 1.0), friction=(0.12, 1.0))]
COND = {   # 앞 8개 = 1206 실험 2 와 같은 설정
    "Easy": dict(level="easy"), "Medium": dict(level="medium"), "Hard": dict(level="hard"), "Mixed": dict(level="mixed"),
    "Heavy": dict(level=dict(M0, mass=(0.6, 1.0))), "Slippery": dict(level=dict(M0, friction=(0.12, 0.25))),
    "Strong shock": dict(level="mixed", low_over=dict(push_accel=[25.0, 50.0], push_prob=1.0)),
    "Combined": dict(level=dict(M0, pit=(0.09, 0.24), shapes=("sphere", "cube", "box", "cyl"), mass=(0.3, 0.8), friction=(0.2, 0.6)),
                     n_objects=[10, 12], low_over=dict(obs_delay=0.2, push_accel=[15.0, 35.0])),
    # 여기부터 새 조건
    "Train-dist": dict(level="mixed", layout_mix=DR, adapt=dict(shock_mix=True)),        # 새 RL 들의 학습 분포 그대로
    "Occlusion": dict(level="mixed", adapt=dict(occl=dict(p=0.15))),
    "Light (OOD)": dict(level=dict(M0, mass=(0.01, 0.04), friction=(1.0, 1.5))),        # 학습 범위보다 가볍고 덜 미끄러움
    "Heavier (OOD)": dict(level=dict(M0, mass=(1.0, 1.3))),
    "Slipperier (OOD)": dict(level=dict(M0, friction=(0.08, 0.12))),
}
OLD8 = list(COND)[:8]


def cfg(cond, pol):
    """pol = dict(low=spec, low_over=..., adapt=...)"""
    c = {k: v for k, v in COND[cond].items() if k not in ("low_over", "adapt")}
    c["low"] = pol["low"]
    c["low_over"] = dict(COND[cond].get("low_over", {}), **pol.get("low_over", {}))
    c["adapt"] = dict(COND[cond].get("adapt", {}), **pol.get("adapt", {}))
    return c


def make_env(low, adapt=None, **kw):
    env = C.make_env("partial", low=LOW_RULE, **kw)
    upgrade(env, **(adapt or {}))
    env.low_pol = build(low)
    return env


# ============================================================================================ 실행 (기록 포함)
_LP = {}


def get_env(c):
    """에피소드마다 새 PyBullet 세계를 만든다 (0.01초). 1204/1206 처럼 세계를 재사용하면 이전 판의 상태가 남아
    같은 시드라도 결과가 달라진다 (check_same.py). 운반 정책은 프로세스 안에서 한 번만 만든다."""
    c = {a: (tuple(b) if a == "n_objects" else b) for a, b in c.items()}
    k = json.dumps(c["low"], sort_keys=True)
    if k not in _LP:
        _LP[k] = build(c["low"])
    env = C.make_env("partial", low=LOW_RULE, **{a: b for a, b in c.items() if a not in ("low", "adapt")})
    upgrade(env, **c.get("adapt", {}))
    env.low_pol = _LP[k]
    return env


def decode(env, a):
    a = np.asarray(a, float).ravel()
    return env.f_min + (a[0] + 1) / 2 * (env.f_max - env.f_min), env.v_min + (a[-1] + 1) / 2 * (env.v_max - env.v_min)


def episode(env, pol, seed, rec=None):
    """rec=None: 1206 과 같은 에피소드 지표.  rec='att': 시도별 행동·물리 기록도.  rec='step': 제어 스텝 기록도."""
    if rec is None:
        s = C.episode(env, pol, seed)
        if env.low.occl is not None:
            s["hidden"] = env.low.n_hidden / max(env.low.n_frames, 1)
        return s, []
    base, S = env.low_pol, []

    def wrapped(o, e):
        a = base(o, e)
        if e.target is not None:
            F, v = decode(e, a)
            pr = e.probing()
            if pr:
                F, v = e.probe["F"], e.probe["v"]
            ob = e.objects[e.target]
            sl = o[PO["slip"]] / 20.0 + o[PO["hand_v"]] * e.obs_delay
            S.append(dict(k=len(env.log), ph=e.phase, pt=e.phase_steps * e.dt, F=F, v=v, pr=pr, slip=float(np.linalg.norm(sl)),
                          m=ob.mass, mu=ob.friction, size=ob.size, shape=ob.shape, pf=e.pf.tolist(), ptrue=e.ptrue.tolist(),
                          fr=[float(x) for x in (*o[PO["rel"]], o[PO["contact"]], *o[PO["slip"]], o[PO["slip_norm"]])]))
        return a
    env.low_pol = wrapped
    try:
        s = C.episode(env, pol, seed)
    finally:
        env.low_pol = base
    if rec == "step":
        for x in S:
            x["seed"] = int(seed)
        return s, S
    return s, attempts(env.log, S, seed)


def _m(xs):
    return float(np.mean(xs)) if len(xs) else np.nan


def attempts(log, S, seed, th=0.03):
    D = pd.DataFrame(S)
    out = []
    for k, ev in enumerate(log):
        g = D[D.k == k] if len(D) else D
        if not len(g):
            continue
        np_ = g[~g.pr]
        r = dict(seed=int(seed), att=k, m=g.m.iloc[0], mu=g.mu.iloc[0], size=g["size"].iloc[0], shape=g["shape"].iloc[0],
                 **{x: ev[x] for x in ("succ", "lift", "drop", "miss", "air", "force", "dt")},
                 F_close=_m(np_[np_.ph == "CLOSE"].F), F_lift=_m(np_[np_.ph == "LIFT"].F),
                 F_carry=_m(np_[np_.ph.isin(["TRANSPORT", "LOWER"])].F), v_lift=_m(np_[np_.ph == "LIFT"].v),
                 v_carry=_m(np_[np_.ph == "TRANSPORT"].v), probe_end=bool(g.pr.iloc[-1]),
                 pf=g.pf.iloc[-1], ptrue=g.ptrue.iloc[-1])
        c = g[g.ph.isin(list(CARRY_PHASES)) & ~g.pr].reset_index(drop=True)
        hit = np.flatnonzero(c.slip.values > th)
        if len(hit) and hit[0] >= 1:
            t = hit[0]
            r.update(slip_t=int(t), F_pre=_m(c.F[max(0, t - 3):t]), F_post=_m(c.F[t:t + 3]), v_pre=_m(c.v[max(0, t - 3):t]),
                     v_post=_m(c.v[t:t + 3]))
        out.append(r)
    return out


def _work(a):
    label, spec, c, seeds, rec = a
    import torch
    torch.set_num_threads(1)
    pol = C.get_policy(spec)
    E, A = [], []
    for s in seeds:
        env = get_env(c)
        e, att = episode(env, pol, s, rec)
        env.close()
        E.append(dict(e, label=label))
        A += [dict(x, label=label) for x in att]
    return E, A


def evaluate(jobs, cache, procs=None, chunk=10, rec=None):
    """jobs: [(label, 상위 정책 spec, env cfg, seeds)]   끝난 (label, seed) 는 캐시에서 건너뛴다.
    rec 가 있으면 시도별/스텝별 기록을 cache 옆 <이름>_att.jsonl 에 함께 저장."""
    procs = procs or int(os.environ.get("NPROC", 18))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    acache = cache.replace(".jsonl", f"_{rec}.jsonl") if rec else None
    old = pd.read_json(cache, lines=True) if os.path.exists(cache) and os.path.getsize(cache) else pd.DataFrame()
    done = set(zip(old.label, old.seed)) if len(old) else set()
    T = []
    for lab, spec, c, seeds in jobs:
        s = [int(x) for x in seeds if (lab, int(x)) not in done]
        T += [(lab, spec, c, s[i:i + chunk], rec) for i in range(0, len(s), chunk)]
    rows = []
    if T:
        print(f"evaluate: {len(T)} chunks -> {os.path.basename(cache)}", flush=True)
        with get_context("fork").Pool(procs) as pool:
            for i, (E, A) in enumerate(pool.imap_unordered(_work, T)):
                rows += E
                with open(cache, "a") as f:
                    f.write("".join(json.dumps(x) + "\n" for x in E))
                if acache and A:
                    with open(acache, "a") as f:
                        f.write("".join(json.dumps(x) + "\n" for x in A))
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(T)}", flush=True)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    return df[df.label.isin({j[0] for j in jobs})].reset_index(drop=True)


def load_att(cache, rec="att", labels=None):
    f = cache.replace(".jsonl", f"_{rec}.jsonl")
    if not os.path.exists(f):
        return pd.DataFrame()
    d = pd.read_json(f, lines=True)
    d = d.drop_duplicates(["label", "seed", "att"] if "att" in d else None)
    return d[d.label.isin(labels)] if labels is not None else d


# ============================================================================================ 정책 목록
def fixed(F, speeds=SP0, react=None):
    return dict(kind="po_rule", F=float(F), speeds=speeds, **({"react": react} if react else {}))


def js(path):
    return json.load(open(path)) if os.path.exists(path) else None


A1 = os.path.join(HERE, "exp1_adapt")
MODELS = os.path.join(A1, "models")
B6M = os.path.join(B6, "exp2_low", "models")
VARIANTS = {   # 새로 학습하는 SAC: 관측·Probing 설정
    "hist": dict(low_over=dict(history=8), adapt={}),
    "probe": dict(low_over=dict(history=8), adapt=dict(feat="probe")),       # + probe 설정 (pilot 에서 고름)
    "full": dict(low_over={}, adapt=dict(feat="phys")),
}
PROBE = js(os.path.join(HERE, "pilot", "probe.json"))        # pilot 에서 고른 Probing 조건 {"F", "v", "T", "key"}
if PROBE:
    VARIANTS["probe"]["adapt"]["probe"] = {k: PROBE[k] for k in ("F", "v", "T")}


# ============================================================================================ 정책 목록 (실험 1·2 공용)
EVAL = os.path.join(HERE, "results", "episodes.jsonl")      # 두 실험이 함께 쓰는 평가 캐시 (판마다 새 세계 -> 같은 (정책, 조건, 시드) 는 같은 값)
SEEDS = range(10000, 10300)                                 # 1206 실험 2 와 같은 평가 배치 300판
NAMES = {"hist": "History SAC", "probe": "Probe+History SAC", "full": "SAC-Full (ref)"}


def sac(path):
    return dict(kind="sac", path=path)


def policies():
    """이름 -> {학습 시드: dict(low=spec, low_over=..., adapt=...)}"""
    R = js(os.path.join(A1, "results", "rules.json")) or {}
    P = {"Fixed 8N (tuned)": {0: dict(low=LOW_RULE)}}
    for k, n in (("fixed", "Fixed (DR-tuned)"), ("adaptive", "Adaptive (DR-tuned)"), ("probing", "Probing rule")):
        if k in R:
            P[n] = {0: dict(low=R[k]["spec"], adapt=R[k]["adapt"])}
    P["SAC"] = {s: dict(low=sac(p)) for s, p in C.LOW_SAC.items()}
    P["Randomized SAC"] = {s: dict(low=sac(os.path.join(B6M, f"dr_sac_s{s}.zip"))) for s in (0, 1, 2)}
    for v, n in NAMES.items():
        ms = {s: os.path.join(MODELS, f"{v}_s{s}.zip") for s in (0, 1, 2)}
        if all(os.path.exists(p) for p in ms.values()):
            P[n] = {s: dict(low=sac(p), **VARIANTS[v]) for s, p in ms.items()}
    return P


ORACLE = js(os.path.join(B6, "exp2_low", "results", "oracle_rule.json"))     # 1206 조건별 재튜닝 규칙 (앞 8개 조건만)


def jobs(names, conds, P=None, seeds=SEEDS):
    P = P or policies()
    J = []
    for c in conds:
        for n in names:
            if n == "Oracle rule (ref)":
                if c in ORACLE:
                    J.append((f"{n}|{c}@0", C.HEUR, cfg(c, dict(low=ORACLE[c]["spec"])), seeds))
                continue
            for s, pol in P.get(n, {}).items():
                J.append((f"{n}|{c}@{s}", C.HEUR, cfg(c, pol), seeds))
    return J


def load(d):
    d = C.split(d)
    d[["policy", "cond"]] = d.name.str.split("|", expand=True)
    d["ret_noforce"] = d.ret + d.force
    return d


def diffs(d, pairs, conds, vals=("ret",)):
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


REC_CONDS = ("Mixed", "Heavy", "Slippery", "Train-dist")    # 이 조건들은 시도별 행동·물리도 기록 (행동 분석용)


def run(J, chunk=10):
    """평가 실행. REC_CONDS 조건은 시도별 기록을 함께 남긴다 (같은 판은 항상 같은 방식으로 기록되도록 조건으로 나눔)."""
    is_rec = lambda j: j[0].split("|")[1].split("@")[0] in REC_CONDS  # noqa: E731
    a = evaluate([j for j in J if is_rec(j)], EVAL, rec="att", chunk=chunk)
    b = evaluate([j for j in J if not is_rec(j)], EVAL, chunk=chunk)
    return load(pd.concat([a, b], ignore_index=True))
