"""실험 2~6 평가 (최종 평가 시드 10000~10099, mixed).   python evaluate.py exp2|exp3|exp4|exp5|exp6
학습 시드마다 100판. 요약표의 95% CI 는 학습 시드와 평가 배치를 함께 다시 뽑은 bootstrap 이다 (규칙은 학습 시드가 없으므로 배치만)."""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

from pile_env import LEVELS
from run import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = dict(level="mixed")
SEEDS = range(10000, 10100)
W = json.load(open(os.path.join(HERE, "heuristic.json")))["w"]
RULES = {"Random": dict(kind="rule", name="random"), "Nearest": dict(kind="rule", name="nearest"), "Highest": dict(kind="rule", name="highest"),
         "Accessible": dict(kind="rule", name="accessible"), "Optimized heuristic": dict(kind="rule", name="heuristic", w=W)}


def nets(sub, pat):
    """{이름: {학습 시드: spec}}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, sub, pat + "_s?.pt"))):
        n, s = re.match(r"(.+)_s(\d+)\.pt", os.path.basename(p)).groups()
        out.setdefault(n, {})[int(s)] = dict(kind="net", path=p)
    return out


def ci(g, n=2000):
    M = g.pivot_table(index="ts", columns="seed", values="ret").values
    r = np.random.default_rng(0)
    i, j = r.integers(M.shape[0], size=(n, M.shape[0])), r.integers(M.shape[1], size=(n, M.shape[1]))
    return np.percentile([np.nanmean(M[a][:, b]) for a, b in zip(i, j)], [2.5, 97.5])


def summarize(d, by):
    """label = 이름@학습시드 -> 이름별 평균, 학습 시드 간 표준편차, 95% CI"""
    d = d.copy()
    d[["name", "ts"]] = d.label.str.rsplit("@", n=1, expand=True)
    rows = []
    for k, g in d.groupby(by):
        s = g.groupby("ts").ret.mean()
        lo, hi = ci(g)
        rows.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), ret=s.mean(), seed_sd=s.std(), ep_sd=g.ret.std(), lo=lo, hi=hi,
                         succ=g.succ.mean(), frac=g.frac.mean(), miss_rate=g.miss.sum() / g.attempts.sum(),
                         drop_rate=g.air.sum() / g.attempts.sum(), force=g.force.mean(), attempts=g.attempts.mean(),
                         time=g.dt.mean(), acc=g.acc.mean(), seeds=len(s), n=len(g)))
    return pd.DataFrame(rows)


def run(exp, jobs, by=("name",), extra=None):
    res = os.path.join(HERE, exp, "results")
    os.makedirs(res, exist_ok=True)
    d = evaluate(jobs, cache=os.path.join(res, "episodes.jsonl"))
    if extra:
        d = extra(d)
    s = summarize(d, list(by))
    s.to_csv(os.path.join(res, "summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(s.sort_values("ret", ascending=False).round(2).to_string())
    return d, s


def rule_jobs(cfg=MAIN, tag=""):
    return [(f"{n}{tag}@0", p, cfg, SEEDS) for n, p in RULES.items()]


def net_jobs(N, cfg=MAIN, tag=""):
    return [(f"{n}{tag}@{s}", p, cfg, SEEDS) for n, ss in N.items() for s, p in ss.items()]


def exp2():
    J = rule_jobs()
    N = nets("models", "*")
    J += net_jobs({k: v for k, v in N.items() if k in ("dqn", "ddqn", "a2c_n1", "a2c_n5", "ppo")})
    run("exp2_algorithms", J)
    # 학습 곡선: 체크포인트를 평가 (검증 시드 300~, 50판)
    C = []
    for p in sorted(glob.glob(os.path.join(HERE, "models", "*_s?_*.pt"))):
        n, s, t = re.match(r"(.+)_s(\d)_(\d+)\.pt", os.path.basename(p)).groups()
        if n in ("dqn", "ddqn", "a2c_n1", "a2c_n5", "ppo") and int(t) in (2500, 5000, 10000, 15000, 20000):
            C.append((f"{n}|{t}@{s}", dict(kind="net", path=p), MAIN, range(300, 350)))
    d = evaluate(C, cache=os.path.join(HERE, "exp2_algorithms", "results", "curve.jsonl"))
    s = summarize(d, ["name"])
    s[["algo", "t"]] = s.name.str.split("|", expand=True)
    s.to_csv(os.path.join(HERE, "exp2_algorithms", "results", "curve.csv"), index=False)


def exp4():
    N = nets("models", "*")
    keep = ("ddqn", "ddqn_g0", "ddqn_g90", "a2c_n1", "a2c_n3", "a2c_n5", "ppo", "ppo_l0", "ppo_l100", "ppo_g0")
    run("exp4_horizon", rule_jobs() + net_jobs({k: v for k, v in N.items() if k in keep}))


def exp3():
    B = json.load(open(os.path.join(HERE, "best_rule.json")))
    R = dict(kind="rule", name=B["name"], **({"w": B["w"]} if B.get("w") else {}))
    sel = json.load(open(os.path.join(HERE, "best_rl.json")))["name"]           # 검증 시드에서 가장 좋은 선택 RL
    low = json.load(open(os.path.join(HERE, "exp3_ablation", "chosen_low.json")))["path"]
    SAC = dict(MAIN, low=dict(kind="sac", path=low))
    N = nets("models", "*")
    J = [("A 규칙+규칙@0", R, MAIN, SEEDS), ("B 규칙+SAC@0", R, SAC, SEEDS),
         ("A0 규칙+기존 6N 규칙@0", R, dict(MAIN, low="rule6N"), SEEDS), ("B0 규칙+기존 SAC@0", R, dict(MAIN, low="old_sac"), SEEDS)]
    J += net_jobs({"C RL+규칙": N[sel], "D0 RL(규칙 운반에서 학습)+SAC": {}})
    J += [(f"D0 RL(규칙 운반에서 학습)+SAC@{s}", p, SAC, SEEDS) for s, p in N[sel].items()]
    if sel + "_sac" in N:
        J += [(f"D RL+SAC@{s}", p, SAC, SEEDS) for s, p in N[sel + "_sac"].items()]
    run("exp3_ablation", J)


def exp5():
    N = nets("exp5_offline/models", "*")
    N = {k: v for k, v in N.items() if not k.startswith("dagger_tmp")}
    M = nets("models", "*")
    J = rule_jobs() + net_jobs(N) + net_jobs({k: v for k, v in M.items() if k in ("ppo", "ddqn") or k.startswith("ft_")})
    H = dict(kind="rule", name="heuristic", w=W)
    J.append(("Lookahead 1@0", dict(kind="lookahead", base=H, depth=1, samples=4), MAIN, SEEDS))
    run("exp5_offline", J)


M0 = LEVELS["mixed"]
COND = {
    "Default": {}, "Unseen layout": dict(level=dict(M0, pit=(0.09, 0.24))), "More objects": dict(n_objects=[12, 14]),
    "Unseen shape": dict(level=dict(M0, shapes=("cyl",))), "Heavy": dict(level=dict(M0, mass=(0.6, 1.0))),
    "Slippery": dict(level=dict(M0, friction=(0.12, 0.25))),
    "Delay 100ms": dict(low_over=dict(obs_delay=0.1)), "Delay 200ms": dict(low_over=dict(obs_delay=0.2)), "Delay 300ms": dict(low_over=dict(obs_delay=0.3)),
    "Strong push": dict(low_over=dict(push_accel=[25.0, 50.0], push_prob=1.0)),
    "Combined": dict(level=dict(M0, pit=(0.09, 0.24), shapes=("sphere", "cube", "box", "cyl"), mass=(0.3, 0.8), friction=(0.2, 0.6)), n_objects=[10, 12],
                     low_over=dict(obs_delay=0.2, push_accel=[15.0, 35.0])),
}


def exp6():
    M, O = nets("models", "*"), nets("exp5_offline/models", "*")
    sel = json.load(open(os.path.join(HERE, "best_rl.json")))["name"]
    off = json.load(open(os.path.join(HERE, "best_offline.json")))["name"]
    J = []
    for c, o in COND.items():
        cfg = dict(MAIN, **o)
        J += rule_jobs(cfg, "|" + c)
        J += net_jobs({k: M[k] for k in dict.fromkeys([sel, sel + "_dr"]) if k in M}, cfg, "|" + c)
        J += net_jobs({k: O[k] for k in (off, "teacher_dagger") if k in O}, cfg, "|" + c)

    d, s = run("exp6_generalization", J)
    s[["policy", "cond"]] = s.name.str.split("|", expand=True)
    s.to_csv(os.path.join(HERE, "exp6_generalization", "results", "summary.csv"), index=False)
    print(s.pivot_table(index="cond", columns="policy", values="ret").loc[list(COND)].round(1).to_string())


def delay():
    """실험 6 추가: 규칙 운반은 센서를 보지 않아 지연의 영향을 받지 않는다. 센서를 보는 SAC 운반으로 지연만 늘려 본다."""
    B = json.load(open(os.path.join(HERE, "best_rule.json")))
    R = dict(kind="rule", name=B["name"], **({"w": B["w"]} if B.get("w") else {}))
    low = dict(kind="sac", path=json.load(open(os.path.join(HERE, "exp3_ablation", "chosen_low.json")))["path"])
    sel = json.load(open(os.path.join(HERE, "best_rl.json")))["name"] + "_sac"
    J = []
    for ms in (50, 100, 200, 300):
        c = dict(MAIN, low=low, low_over=dict(obs_delay=ms / 1000))
        J += [(f"규칙+SAC|{ms}@0", R, c, SEEDS)] + net_jobs({f"RL+SAC|{ms}": nets("models", sel)[sel]}, c)
    res = os.path.join(HERE, "exp6_generalization", "results")
    s = summarize(evaluate(J, cache=os.path.join(res, "delay_sac.jsonl")), ["name"])
    s[["policy", "delay_ms"]] = s.name.str.split("|", expand=True)
    s.to_csv(os.path.join(res, "delay_sac.csv"), index=False)
    print(s.pivot_table(index="delay_ms", columns="policy", values="ret").loc[["50", "100", "200", "300"]].round(1).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
