"""가설별 핵심 비교 (같은 평가 배치끼리 짝지은 차이, 95% CI).   python analysis.py -> stats.csv
CI 는 학습 시드와 평가 배치를 함께 다시 뽑은 bootstrap. 같은 정책을 여러 실험에서 다시 잰 값은 모두 평균해서 쓴다."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    D = []
    for e in ("exp1_heuristics", "exp2_algorithms", "exp3_ablation", "exp4_horizon", "exp5_offline", "exp6_generalization"):
        d = pd.read_json(os.path.join(HERE, e, "results", "episodes.jsonl"), lines=True)[["label", "seed", "ret"]]
        if e == "exp1_heuristics":
            d = d[d.label.str.startswith("mixed|")].assign(label=lambda t: t.label.str[6:] + "@0")
        if e == "exp3_ablation":
            d["label"] = d.label.replace({"A 규칙+규칙@0": "Optimized heuristic@0"}, regex=False)
            d["label"] = d.label.str.replace("C RL+규칙@", "a2c_n1@", regex=False)
        D.append(d)
    d = pd.concat(D, ignore_index=True)
    d[["name", "ts"]] = d.label.str.rsplit("@", n=1, expand=True)
    d["name"] = d.name.str.replace("|Default", "", regex=False)
    return d


def mat(d, n):
    """행 = 학습 시드, 열 = 평가 배치"""
    return d[d.name == n].pivot_table(index="ts", columns="seed", values="ret").sort_index(axis=1)


def diff(a, b, n=4000, seed=0):
    r = np.random.default_rng(seed)
    c = a.columns.intersection(b.columns)
    a, b = a[c].values, b[c].values
    out = np.empty(n)
    for i in range(n):
        j = r.integers(len(c), size=len(c))
        out[i] = a[r.integers(len(a), size=len(a))][:, j].mean() - b[r.integers(len(b), size=len(b))][:, j].mean()
    return a.mean(), b.mean(), a.mean() - b.mean(), *np.percentile(out, [2.5, 97.5])


H = "Optimized heuristic"
PAIRS = {
    "H1 규칙의 한계": [("Lookahead 1", H), ("Lookahead 3", H)],
    "RL 선택 vs 규칙 선택": [(a, H) for a in ("a2c_n1", "a2c_n5", "ppo", "dqn", "ddqn")],
    "H2 선택 vs 운반": [("a2c_n1", H), ("B 규칙+SAC", H), ("D RL+SAC", "a2c_n1"), ("D RL+SAC", "B 규칙+SAC"), ("D RL+SAC", H)],
    "H3 장기 vs 근시안": [("ppo", "ppo_g0"), ("ddqn", "ddqn_g0"), ("ddqn_g90", "ddqn_g0"), ("a2c_n5", "a2c_n1"), ("ppo_l100", "ppo_l0")],
    "H4 오프라인 RL vs 모방": [(f"{d}_{a}", f"{d}_bc") for d in ("expert", "noisy", "mixed", "random") for a in ("dqn", "cql", "iql")]
    + [("mixed_dqn", H), ("expert_bc", H), ("mixed_dqn", "ppo"), ("ft_bc", "expert_bc"), ("ft_cql", "mixed_cql"), ("teacher_dagger", "teacher_bc"),
       ("teacher_dagger", H)],
}
PAIRS["H5 다양한 환경 학습"] = [(f"a2c_n1_dr{c}", f"a2c_n1{c}") for c in
                         ("", "|Unseen layout", "|More objects", "|Unseen shape", "|Heavy", "|Slippery", "|Strong push", "|Combined")]

if __name__ == "__main__":
    d = load()
    R = []
    for h, P in PAIRS.items():
        for a, b in P:
            A, B = mat(d, a), mat(d, b)
            if len(A) and len(B):
                R.append((h, a, b, *diff(A, B)))
    s = pd.DataFrame(R, columns="가설 A B ret_A ret_B 차이 lo hi".split())
    s["유의"] = np.where((s.lo > 0) | (s.hi < 0), "O", "")
    s.to_csv(os.path.join(HERE, "stats.csv"), index=False)
    print(s.round(1).to_string())
