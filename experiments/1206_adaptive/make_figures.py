"""1206_adaptive 그림 (figures/*.png). 각 실험의 results/*.csv 와 시도별 기록만 읽는다.   python make_figures.py"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIG = os.path.join(HERE, "figures")
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]     # 범주 색 (고정 순서)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
for f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Sans CJK JP", "UnDotum"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

COND = ["Easy", "Medium", "Hard", "Mixed", "Heavy", "Slippery", "Train-dist", "Strong shock", "Combined", "Occlusion", "Light (OOD)",
        "Heavier (OOD)", "Slipperier (OOD)"]
# 정책별 색은 실험 전체에서 고정 (회색 = 규칙, 색 = RL)
POL = {"Fixed 8N (tuned)": "#8a8a8a", "Fixed (DR-tuned)": "#4d4d4d", "Adaptive (DR-tuned)": "#b0b0b0", "Probing rule": "#191919", "Oracle rule (ref)": "#6e6e6e",
       "SAC": S[0], "Randomized SAC": S[1], "History SAC": S[2], "Probe+History SAC": S[6], "SAC-Full (ref)": S[4]}
MK = {"Fixed 8N (tuned)": "o", "Fixed (DR-tuned)": "o", "Adaptive (DR-tuned)": "s", "Probing rule": "D", "Oracle rule (ref)": "X", "SAC": "^", "Randomized SAC": "v",
      "History SAC": "o", "Probe+History SAC": "D", "SAC-Full (ref)": "*"}


def read(exp, name="summary.csv"):
    f = os.path.join(HERE, exp, "results", name)
    return pd.read_csv(f) if os.path.exists(f) else None


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def pilot():
    f = os.path.join(HERE, "pilot", "summary.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    s = s[s.probe != "none"].reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    y = np.arange(len(s))[::-1]
    for k, (src, c, lab) in enumerate((("true", S[0], "실제 위치 (PyBullet 정답)"), ("meas", S[1], "카메라 측정값 (잡음 5mm·지연 50ms)"))):
        ax[0].barh(y + (0.2 if k == 0 else -0.2), s[f"rho_sag_{src}"], height=0.36, color=c, label=lab)
    ax[0].set_yticks(y, s.probe, color=TEXT)
    ax[0].set_ylim(-0.6, y.max() + 1.2)
    ax[0].set_xlabel("처짐과 어려움 log(질량/마찰) 의 Spearman 상관")
    ax[0].set_title("물리 신호는 있지만 센서 잡음에 묻힌다")
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=8)
    ax[0].xaxis.grid(True, color=GRID)
    ax[0].set_axisbelow(True)
    base = pd.read_csv(os.path.join(HERE, "pilot", "summary.csv")).ret.iloc[0]
    ax[1].axvline(base, color=REF, ls="--", lw=1)
    ax[1].set_ylim(-0.6, y.max() + 1.2)
    ax[1].annotate(f"Probing 없음 ({base:.1f})", (base, y.max() + 0.7), color=TEXT2, fontsize=8, ha="right", xytext=(-4, 0), textcoords="offset points")
    ax[1].plot(s.ret, y, "o", color=S[0], ms=7, mec="white")
    for yi, r in zip(y, s.ret):
        ax[1].annotate(f"{r:.1f}", (r, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax[1].set_yticks(y, [""] * len(s))
    ax[1].set_xlabel("리턴 (학습 분포, 튜닝 시드 160판)")
    ax[1].set_title("약한 힘으로 시험하면 그 자체로 손해")
    ax[1].xaxis.grid(True, color=GRID)
    ax[1].set_axisbelow(True)
    save(fig, "pilot_probe.png")


def exp1():
    s = read("exp1_adapt")
    if s is None:
        return
    pols = [p for p in POL if p in set(s.policy)]
    conds = [c for c in COND if c in set(s.cond)]
    n = len(conds)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 0.32 * len(pols) * rows + 1.2 * rows), sharey=True)
    for i, (ax, c) in enumerate(zip(axes.flat, conds)):
        g = s[s.cond == c].set_index("policy")
        y = np.arange(len(pols))[::-1]
        for yi, p in zip(y, pols):
            if p not in g.index:
                continue
            r = g.loc[p]
            ax.plot([r.lo, r.hi], [yi, yi], color=POL[p], lw=2, solid_capstyle="round")
            ax.plot(r.ret, yi, MK[p], color=POL[p], ms=7, mec="white", mew=1)
        ax.set_title(c, fontsize=10)
        if i % cols == 0:
            ax.set_yticks(y, pols, color=TEXT, fontsize=8)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("실험 1. 운반 정책별 리턴 (점 = 평균, 선 = 95% CI)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "exp1_return.png")
    # 속도와 안전: 물체 1개당 시간 vs 낙하율
    cs = [c for c in ("Easy", "Mixed", "Heavy", "Slippery") if c in conds]
    fig, axes = plt.subplots(1, len(cs), figsize=(3.6 * len(cs), 3.6))
    for ax, c in zip(np.atleast_1d(axes), cs):
        g = s[s.cond == c]
        for p in pols:
            r = g[g.policy == p]
            if len(r):
                ax.plot(r.time_per_succ, r.drop_rate * 100, MK[p], color=POL[p], ms=9 if p != "SAC-Full (ref)" else 12, mec="white", label=p)
        ax.set_title(c)
        ax.set_xlabel("물체 1개당 시간 [s]")
        ax.grid(True, color=GRID)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel("운반 중 낙하율 [%]")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle("느릴수록 안전하지만 덜 뽑는다: 왼쪽 아래가 좋다", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "exp1_speed_safety.png")


def exp2():
    s, f = read("exp2_verify"), read("exp2_verify", "frontier.csv")
    if s is None:
        return
    cs = ["Mixed", "Heavy", "Slippery", "Train-dist"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    fixed = s[s.policy.str.startswith("Fixed")].copy()
    fixed["F"] = fixed.policy.str.extract(r"(\d+)N").astype(float)
    show = {"History SAC": POL["History SAC"], "Probe+History SAC": POL["Probe+History SAC"], "Phase-time rule (History SAC)": "#b0b0b0",
            "History SAC-Ablation": S[5]}
    mk = {"History SAC": "o", "Probe+History SAC": "D", "Phase-time rule (History SAC)": "s", "History SAC-Ablation": "X"}
    for ax, c in zip(axes, cs):
        g = fixed[fixed.cond == c].sort_values("F")
        ax.plot(g.grip_F, g.drop_rate * 100, "-", color=REF, lw=2)
        ax.plot(g.grip_F, g.drop_rate * 100, "o", color=REF, ms=5)
        for _, r in g.iterrows():
            ax.annotate(f"{r.F:.0f}N", (r.grip_F, r.drop_rate * 100), xytext=(3, 4), textcoords="offset points", fontsize=7, color=TEXT2)
        for p, col in show.items():
            r = s[(s.cond == c) & (s.policy == p)]
            if len(r):
                ax.plot(r.grip_F, r.drop_rate * 100, mk[p], color=col, ms=9, mec="white", label=p)
        ax.set_title(c)
        ax.set_xlabel("잡는 동안 평균 힘 [N]")
        ax.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("운반 중 낙하율 [%]")
    axes[0].plot([], [], "-o", color=REF, ms=5, label="고정 힘 규칙 4~10N")
    axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle("실험 2. 고정 힘 경계선보다 왼쪽 아래 = 같은 낙하율을 더 적은 힘으로", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "exp2_frontier.png")
    behavior()


def behavior():
    import ca
    a = ca.load_att(ca.EVAL)
    if not len(a):
        return
    a = a[a.seed >= 10000].copy()
    a[["name", "ts"]] = a.label.str.rsplit("@", n=1, expand=True)
    a[["policy", "cond"]] = a.name.str.split("|", expand=True)
    pols = ["Fixed 8N (tuned)", "Probing rule", "SAC", "Randomized SAC", "History SAC", "Probe+History SAC", "SAC-Full (ref)"]
    a = a[a.policy.isin(pols)]
    a["hx"] = np.log(a.m / a.mu)
    cs = ["Train-dist", "Mixed"]
    fig, axes = plt.subplots(2, len(cs), figsize=(11, 7), sharex="col")
    for j, c in enumerate(cs):
        g = a[a.cond == c].copy()
        g["q"] = pd.qcut(g.hx, 5, labels=False)
        for p in pols:
            h = g[g.policy == p]
            if not len(h):
                continue
            m = h.groupby("q")[["F_carry", "v_carry"]].mean()
            for i, y in enumerate(("F_carry", "v_carry")):
                axes[i, j].plot(m.index + 1, m[y], "-" + MK[p], color=POL[p], lw=2, ms=6, mec="white", label=p)
        axes[0, j].set_title(c)
        axes[1, j].set_xticks(range(1, 6))
        axes[1, j].set_xlabel("어려움 5분위 (1 = 가볍고 덜 미끄러움, 5 = 무겁고 미끄러움)")
        for i in range(2):
            axes[i, j].grid(True, color=GRID)
            axes[i, j].set_axisbelow(True)
    axes[0, 0].set_ylabel("운반 중 평균 힘 [N]")
    axes[1, 0].set_ylabel("운반 중 평균 속도 [m/s]")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle("물체가 어려울수록 힘을 올리고 속도를 줄이나 (실제 질량·마찰은 분석에만 사용)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "exp2_behavior.png")


if __name__ == "__main__":
    pilot()
    exp1()
    exp2()
