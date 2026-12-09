"""1204 실험 그림 (figures/*.png). 각 실험의 results/*.csv 만 읽는다.   python make_figures.py"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]      # 범주 색은 이 순서 그대로 쓴다
REF = "#8a8a8a"
H = "Optimized heuristic"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def read(exp, name="summary.csv"):
    return pd.read_csv(os.path.join(HERE, exp, "results", name))


def dots(ax, rows, colors, xlim=None, ref=None, ref_name=None):
    """rows = [(이름, 평균, lo, hi)], 위에서 아래로."""
    y = np.arange(len(rows))[::-1]
    if ref is not None:
        ax.axvline(ref, color=REF, lw=1, ls="--")
        if ref_name:
            ax.annotate(ref_name, (ref, 1), xycoords=("data", "axes fraction"), xytext=(4, -2), textcoords="offset points",
                        va="top", color=TEXT2, fontsize=8)
    for yi, (n, m, lo, hi), c in zip(y, rows, colors):
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(m, yi, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{m:.1f}", (hi, yi), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9,
                    bbox=dict(fc="white", ec="none", pad=0.8))
    ax.set_yticks(y, [r[0] for r in rows], color=TEXT)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    if xlim:
        ax.set_xlim(*xlim)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


def exp1():
    s = read("exp1_heuristics")
    P = ["Random", "Nearest", "Highest", "Accessible", H, "Lookahead 1", "Lookahead 3"]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for a, (lv, t) in zip(ax, (("easy", "Easy (spread out)"), ("medium", "Medium (one layer)"), ("hard", "Hard (stacked balls)"),
                               ("mixed", "Mixed (stacked, varied)"))):
        d = s[s.level == lv].set_index("policy").loc[P]
        dots(a, [(p, *d.loc[p, ["ret", "lo", "hi"]]) for p in P], [REF] * 4 + [C[0]] + [C[1]] * 2, (-60, 95))
        a.set(title=t, xlabel="return")
    fig.text(0.5, -0.04, "Gray: simple rules   Blue: tuned rule   Orange: lookahead (uses the simulator, reference only)   Bars: 95% CI over 100 layouts",
             ha="center", color=TEXT2, fontsize=9)
    save(fig, "exp1_heuristics.png")


def exp2():
    s, c = read("exp2_algorithms").set_index("name"), read("exp2_algorithms", "curve.csv")
    A = [("ddqn", "Double DQN"), ("a2c_n1", "A2C (1-step)"), ("a2c_n5", "A2C (5-step)"), ("ppo", "PPO"), ("dqn", "DQN")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for (a, n), col in zip(A, C):
        d = c[c.algo == a].sort_values("t")
        ax[0].plot(d.t / 1000, d.ret, "-o", color=col, lw=2, ms=5, mec="white", mew=1, label=n)
    ax[0].set(title="Learning curves (validation layouts)", xlabel="grasp attempts (x1000)", ylabel="return", ylim=(35, 60))
    ax[0].yaxis.grid(True, color=GRID, lw=0.8)
    ax[0].legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    dots(ax[1], [(n, *s.loc[a, ["ret", "lo", "hi"]]) for a, n in A], C, (38, 56), s.loc[H, "ret"], "tuned rule")
    ax[1].set(title="Final test (5 training seeds, 100 layouts each)", xlabel="return")
    save(fig, "exp2_algorithms.png")


def exp3():
    s = read("exp3_ablation").set_index("name")
    R = [("Rule selection + rule transport", "A 규칙+규칙", REF), ("RL selection + rule transport", "C RL+규칙", C[0]),
         ("Rule selection + SAC transport", "B 규칙+SAC", C[1]), ("RL selection + SAC transport", "D RL+SAC", C[2])]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    dots(ax, [(n, *s.loc[k, ["ret", "lo", "hi"]]) for n, k, _ in R], [c for *_, c in R], (38, 66))
    ax.set(title="What helps more: choosing the object or moving it?", xlabel="return")
    save(fig, "exp3_ablation.png")


def exp4():
    s = read("exp4_horizon").set_index("name")
    G = [("Double DQN: discount", [("0 (greedy)", "ddqn_g0"), ("0.9", "ddqn_g90"), ("0.99", "ddqn")], C[0]),
         ("A2C: n-step", [("1", "a2c_n1"), ("3", "a2c_n3"), ("5", "a2c_n5")], C[1]),
         ("PPO: GAE lambda", [("discount 0 (greedy)", "ppo_g0"), ("0", "ppo_l0"), ("0.95", "ppo"), ("1.0", "ppo_l100")], C[2])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 2.6))
    for a, (t, R, c) in zip(ax, G):
        dots(a, [(n, *s.loc[k, ["ret", "lo", "hi"]]) for n, k in R], [c] * len(R), (38, 56), s.loc[H, "ret"], "tuned rule")
        a.set(title=t, xlabel="return")
    save(fig, "exp4_horizon.png")


def exp5():
    s = read("exp5_offline").set_index("name")
    A = [("bc", "Imitation (BC)"), ("dqn", "Offline DQN"), ("cql", "CQL"), ("iql", "IQL")]
    fig, ax = plt.subplots(1, 4, figsize=(14, 2.6), sharey=True)
    for a, (d, t) in zip(ax, (("expert", "Expert data"), ("noisy", "Noisy expert (30% random)"), ("mixed", "Mixed rules"), ("random", "Random data"))):
        dots(a, [(n, *s.loc[f"{d}_{k}", ["ret", "lo", "hi"]]) for k, n in A], C, (-20, 72), s.loc["ppo", "ret"], "online PPO")
        a.set(title=t, xlabel="return")
    save(fig, "exp5_offline.png")


def exp6():
    s, q = read("exp6_generalization"), read("exp6_generalization", "delay_sac.csv")
    cond = ["Default", "Unseen layout", "More objects", "Unseen shape", "Strong push", "Combined", "Heavy", "Slippery"]
    P = [(H, "Tuned rule", REF), ("a2c_n1", "RL", C[0]), ("a2c_n1_dr", "RL + varied training", C[1])]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    y = np.arange(len(cond))[::-1]
    for i, (p, n, c) in enumerate(P):
        d = s[s.policy == p].set_index("cond").loc[cond]
        yy = y + (1 - i) * 0.24
        ax[0].hlines(yy, d.lo, d.hi, color=c, lw=2)
        ax[0].plot(d.ret, yy, "o", color=c, ms=7, mec="white", mew=1.2, label=n)
    ax[0].set_yticks(y, cond, color=TEXT)
    ax[0].axvline(0, color=GRID, lw=1)
    ax[0].xaxis.grid(True, color=GRID, lw=0.8)
    ax[0].set(title="Conditions never seen in training", xlabel="return")
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    for p, n, c in (("규칙+SAC", "rule selection", C[0]), ("RL+SAC", "RL selection", C[1])):
        d = q[q.policy == p].sort_values("delay_ms")
        ax[1].plot(d.delay_ms, d.ret, "-o", color=c, lw=2, ms=6, mec="white", mew=1, label=n)
        ax[1].fill_between(d.delay_ms, d.lo, d.hi, color=c, alpha=0.12, lw=0)
    ax[1].set(title="Sensor delay with SAC transport", xlabel="delay [ms] (trained at 50)", ylabel="return", ylim=(30, 66))
    ax[1].yaxis.grid(True, color=GRID, lw=0.8)
    ax[1].legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "exp6_generalization.png")


if __name__ == "__main__":
    for f in (exp1, exp2, exp3, exp4, exp5, exp6):
        f()
