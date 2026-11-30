"""
experiments/common/runner.py
============================
여러 (정책, 환경 설정, 시드) 조합을 multiprocessing 으로 병렬 평가한다.
각 worker 는 환경/정책을 캐시해서 재사용한다. 결과는 에피소드 단위 DataFrame.

시드 규약 (모든 실험 공통)
- 학습 시드      : 0, 1, 2 (SB3 make_vec_env seed)
- 튜닝 시드      : 200 ~ 299  (규칙 파라미터 격자 탐색, SAC 모방 표 만들기)
- 최종 평가 시드 : 10000 ~ 10099 (100 에피소드, 튜닝/설계에 한 번도 쓰지 않은 시드)
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from multiprocessing import get_context

import numpy as np
import pandas as pd

TUNE_SEED = 200
EVAL_SEED = 10000
EVAL_EPISODES = 100

BASE_TASK = dict(robot="gantry", grip_force=4.0, object_shape="sphere", bin_inner=0.16, prize_chute=True,
                 push_prob=0.5, push_accel=(10.0, 25.0), grasp_offset=0.03,
                 lambda_force=0.5, lambda_time=1.0, observe_object_props=False, observe_slip=True,
                 num_objects=(6, 10))

_ENVS: "OrderedDict[str, object]" = OrderedDict()
_POLS: dict = {}


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _key(d) -> str:
    return json.dumps(d, sort_keys=True, default=list)


def _get_env(env_kwargs):
    from .exp_env import ExpClawEnv
    k = _key(env_kwargs)
    if k in _ENVS:
        _ENVS.move_to_end(k)
        return _ENVS[k]
    while len(_ENVS) >= 4:
        _, old = _ENVS.popitem(last=False)
        old.close()
    kw = dict(env_kwargs)
    if isinstance(kw.get("num_objects"), list):
        kw["num_objects"] = tuple(kw["num_objects"])
    if "push_accel" in kw:
        kw["push_accel"] = tuple(kw["push_accel"])
    kind = kw.pop("env", "exp")
    if kind == "po":        # 불완전 관측 실험 (partial_obs_1126)
        from .po_env import POClawEnv
        env = POClawEnv(**kw)
    elif kind == "latency":  # 관측 지연 변화 실험 (latency_1127)
        from .latency_env import LatencyClawEnv
        if kw.get("delay_range") is not None:
            kw["delay_range"] = tuple(kw["delay_range"])
        env = LatencyClawEnv(**kw)
    else:
        env = ExpClawEnv(**kw)
    _ENVS[k] = env
    return env


def _get_policy(spec):
    from .policies import build_policy
    k = _key(spec)
    if k not in _POLS:
        _POLS[k] = build_policy(spec)
    return _POLS[k]


def run_episode(env, policy, seed: int, record: bool = False):
    obs, info = env.reset(seed=seed)
    ret, steps, traj = 0.0, 0, []
    while True:
        if record:
            rec = _snapshot(env, obs, record == "obs")
        a = policy(obs, env)
        obs, r, term, trunc, info = env.step(a)
        if record:
            rec.update(speed=float(env.last_speed), force=float(env.last_force), reward=float(r),
                       drop=int(info["step_events"]["drop"]), success=int(info["step_events"]["success"]),
                       pushed_after=int(info["pushes"]))
            if getattr(env, "grasp_control", False):     # 집는 위치 보정 행동 (3순위)
                rec.update(adj_x=float(env.grasp_adj[0]), adj_y=float(env.grasp_adj[1]))
            traj.append(rec)
        ret += r
        steps += 1
        if term or trunc:
            break
    row = dict(seed=seed, ret=ret, steps=steps, success_rate=info["success_rate"], acquired=info["acquired"],
               n_objects=info["n_objects"], drops=info["drops"], lifts=info["lifts"], sim_time=info["sim_time"],
               mean_grip_force=info["mean_grip_force"], pushes=info["pushes"], carries=info["carries"],
               shock_drops=info["shock_drops"], grasp_err=float(np.mean(env.grasp_errs)) if getattr(env, "grasp_errs", None) else np.nan,
               grasp_err0=float(np.mean(env.grasp_err0s)) if getattr(env, "grasp_err0s", None) else np.nan)
    # 힘 페널티를 뺀 과제 점수 (힘 고정 과제에선 ret 과 같음): 과제 간 비교용
    row["task_score"] = (env.r_success * info["successes"] + env.r_lift * info["lifts"]
                         - env.p_drop * info["drops"] - env.lambda_time * info["sim_time"])
    return row, traj


def _snapshot(env, obs, record_obs=False):
    """분석용: 결정 시점의 상태 (정책이 보는 관측과 숨겨진 물체 정보)."""
    d = dict(phase=env.phase if env.target is not None else "NONE", phase_t=env.phase_steps * env.dt,
             step=env.steps, pushes_before=env.stats["pushes"])
    if record_obs:
        for i, v in enumerate(np.asarray(obs).ravel()):
            d[f"o{i}"] = float(v)
    if env.target is not None:
        o = env.objects[env.target]
        pos, _ = env._obj_pose(env.target)
        v_obj = np.array(env.pb.getBaseVelocity(o.body_id)[0])
        c = env.ctrl
        rel = pos - c.grasp_center()
        d.update(mass=o.mass, friction=o.friction, size=o.size,
                 rel_xy=float(np.linalg.norm(rel[:2])), rel_z=float(rel[2]),
                 relvel=float(np.linalg.norm(v_obj - c.hand_vel())),
                 rv_x=float((v_obj - c.hand_vel())[0]), rv_y=float((v_obj - c.hand_vel())[1]),
                 rv_z=float((v_obj - c.hand_vel())[2]),
                 hand_speed=float(np.linalg.norm(c.hand_vel())),
                 carry_t=env.carry_steps * env.dt if env.phase in ("LIFT", "TRANSPORT", "LOWER") else 0.0)
        if env.phase in ("LIFT", "TRANSPORT", "LOWER"):
            d["slip"] = float(np.linalg.norm(rel - env.grasp_rel0))
        if getattr(env, "grasp_control", False) and env.phase == "DESCEND":
            # 기계가 정한 집는 위치 - 공 중심 (실제 / 측정)
            d.update(err_x=float(env.grasp_nominal[0] - pos[0]), err_y=float(env.grasp_nominal[1] - pos[1]))
            if env.last_meas is not None:
                d.update(merr_x=float(env.grasp_nominal[0] - env.last_meas[0]),
                         merr_y=float(env.grasp_nominal[1] - env.last_meas[1]))
        _, _, fm = c.finger_contacts(o.body_id)
        d["f_meas"] = fm
    return d


def _task(args):
    label, spec, env_kwargs, seed, record = args
    env = _get_env(env_kwargs)
    pol = _get_policy(spec)
    row, traj = run_episode(env, pol, seed, record)
    row["label"] = label
    if record:
        for t in traj:
            t["label"], t["seed"] = label, seed
    return row, traj


def _clean_jsonl(path):
    """중단 때문에 잘린 줄을 버리고 유효한 줄만 남긴다. -> 유효한 dict 목록"""
    good = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    good.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return good


def evaluate(jobs, processes: int = 4, record=False, verbose: bool = True, cache: str = None):
    """jobs: [(label, spec, env_kwargs, seeds)]  ->  (episode DataFrame, step DataFrame or None)
    record: False | True (단계별 기록) | "obs" (원시 관측까지 기록)
    cache : 경로 접두어. 끝난 에피소드를 <cache>.rows.jsonl / .traj.jsonl 에 바로 저장하고,
            다시 실행하면 이미 끝난 (label, seed) 는 건너뛴다 (중단 후 재개용)."""
    tasks = [(lab, spec, env_kwargs, int(s), record) for lab, spec, env_kwargs, seeds in jobs for s in seeds]
    rows, trajs = [], []
    fr = ft = None
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        rows = _clean_jsonl(cache + ".rows.jsonl")
        done = {(r["label"], int(r["seed"])) for r in rows}
        if record:   # 궤적 파일은 에피소드 행이 있는 것만 남기고 다시 씀
            keep = [t for t in _clean_jsonl(cache + ".traj.jsonl") if (t["label"], int(t["seed"])) in done]
            with open(cache + ".traj.jsonl", "w") as f:
                f.write("".join(json.dumps(t) + "\n" for t in keep))
            del keep
        with open(cache + ".rows.jsonl", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        tasks = [t for t in tasks if (t[0], t[3]) not in done]
        if verbose and done:
            print(f"  cache: {len(done)} episodes already done, {len(tasks)} to run", flush=True)
        fr = open(cache + ".rows.jsonl", "a")
        ft = open(cache + ".traj.jsonl", "a") if record else None
    if tasks:
        ctx = get_context("fork")
        with ctx.Pool(processes, initializer=_init_worker, maxtasksperchild=200) as pool:
            for i, (row, traj) in enumerate(pool.imap_unordered(_task, tasks, chunksize=2)):
                rows.append(row)
                if ft:      # 궤적 먼저, 그 다음 에피소드 행 (행이 있으면 궤적도 완전함)
                    ft.write("".join(json.dumps(t) + "\n" for t in traj))
                    ft.flush()
                elif record:
                    trajs.extend(traj)
                if fr:
                    fr.write(json.dumps(row) + "\n")
                    fr.flush()
                if verbose and (i + 1) % max(1, len(tasks) // 10) == 0:
                    print(f"  {i + 1}/{len(tasks)} episodes", flush=True)
    for fh in (fr, ft):
        if fh:
            fh.close()
    df = pd.DataFrame(rows)
    want = {lab for lab, *_ in jobs}
    df = df[df.label.isin(want)].reset_index(drop=True) if len(df) else df
    if not record:
        return df, None
    tdf = pd.read_json(cache + ".traj.jsonl", lines=True) if ft else pd.DataFrame(trajs)
    return df, tdf


def summarize(df: pd.DataFrame, by="label") -> pd.DataFrame:
    g = df.groupby(by)
    out = pd.DataFrame({
        "return": g["ret"].mean(), "return_se": g["ret"].sem(),
        "success": g["success_rate"].mean(), "drops": g["drops"].mean(),
        "time": g["sim_time"].mean(), "pushes": g["pushes"].mean(), "carries": g["carries"].mean(),
        "shock_drops": g["shock_drops"].mean(), "n": g["ret"].size(),
        "task_score": g["task_score"].mean() if "task_score" in df else np.nan,
        "grip_force": g["mean_grip_force"].mean(),
    })
    out["drop_per_carry"] = g["drops"].sum() / g["carries"].sum().clip(lower=1)
    out["shock_drop_per_push"] = g["shock_drops"].sum() / g["pushes"].sum().clip(lower=1)
    return out.sort_values("return", ascending=False)


def model_env_kwargs(model_path: str, task_override: dict = None) -> dict:
    """학습 때 저장한 <model>_env.json (관측 설정 포함) + 평가 과제 덮어쓰기."""
    p = model_path[:-4] if model_path.endswith(".zip") else model_path
    with open(p + "_env.json") as f:
        kw = json.load(f)
    kw["num_objects"] = (6, 10)
    if task_override:
        kw.update(task_override)
    return kw


def paired_diff(df, a: str, b: str):
    """같은 시드에서 a - b 리턴 차이의 평균과 95% 신뢰구간 (paired)."""
    x = df[df.label == a].set_index("seed")["ret"]
    y = df[df.label == b].set_index("seed")["ret"]
    d = (x - y).dropna()
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return m, m - 1.96 * se, m + 1.96 * se, len(d)
