"""1206 그림 (figures/*.png). 각 실험의 results/*.csv 만 읽는다.   python make_figures.py"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]     # 범주 색 (고정 순서)
GRAYS = ["#c4c4c4", "#8a8a8a", "#4d4d4d"]                                            # 고정 힘 6/8/10N: 힘이 셀수록 진하게
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
for f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Sans CJK JP", "UnDotum"):   # CJK JP 글꼴에도 한글 글리프가 있다
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

COND = ["Easy", "Medium", "Hard", "Mixed", "Heavy", "Slippery", "Strong shock", "Combined"]
POL2 = ["Rule 6N", "Rule 8N (tuned)", "Rule 10N", "Adaptive rule", "Oracle rule", "SAC", "Randomized SAC"]
COL2 = dict(zip(POL2, GRAYS + [S[2], S[3], S[0], S[1]]))
MK2 = dict(zip(POL2, ["o", "o", "o", "s", "D", "^", "v"]))


def read(exp, name="summary.csv"):
    f = os.path.join(HERE, exp, "results", name)
    return pd.read_csv(f) if os.path.exists(f) else None


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def dots(ax, rows, colors, ref=None, labels=True):
    """rows = [(이름, 평균, lo, hi)], 위에서 아래로."""
    y = np.arange(len(rows))[::-1]
    if ref is not None:
        ax.axvline(ref, color=REF, lw=1, ls="--", zorder=0)
    for yi, (n, m, lo, hi), c in zip(y, rows, colors):
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(m, yi, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{m:.1f}", (hi, yi), xytext=(5, 0), textcoords="offset points", va="center", color=TEXT, fontsize=8)
    ax.set_yticks(y, [r[0] for r in rows] if labels else [""] * len(rows), color=TEXT)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def exp2():
    s = read("exp2_low")
    if s is None:
        return
    pols = [p for p in POL2 if p in set(s.policy)]
    # 1. 환경별 리턴
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for i, (ax, c) in enumerate(zip(axs.flat, COND)):
        g = s[s.cond == c].set_index("policy")
        rows = [(p, g.ret[p], g.lo[p], g.hi[p]) for p in pols if p in g.index]
        dots(ax, rows, [COL2[p] for p in pols if p in g.index], ref=g.ret.get("Rule 8N (tuned)"), labels=i % 4 == 0)
        ax.set_title(c)
        lo, hi = min(r[2] for r in rows), max(r[3] for r in rows)
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.22 * (hi - lo))
    for ax in axs[1]:
        ax.set_xlabel("리턴 (95% CI)")
    fig.suptitle("실험 2. 운반 정책별 리턴 (상위 선택 = 튜닝한 규칙 고정, 점선 = Rule 8N)", x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, "exp2_return.png")

    # 2. 낙하율 vs 평균 집게 힘 / 성공당 시간
    for yv, ylab, name in (("grip_F", "잡고 있는 동안 평균 힘 [N]", "exp2_force_vs_drop.png"),
                           ("time_per_succ", "뽑은 물체 1개당 걸린 시간 [s]", "exp2_time_vs_drop.png")):
        fig, axs = plt.subplots(2, 4, figsize=(15, 6.8))
        for ax, c in zip(axs.flat, COND):
            g = s[s.cond == c]
            for p in pols:
                r = g[g.policy == p]
                if len(r):
                    ax.plot(r.drop_rate * 100, r[yv], MK2[p], color=COL2[p], ms=9, mec="white", mew=1.5, label=p)
            ax.set_title(c)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
        for ax in axs[1]:
            ax.set_xlabel("운반 중 낙하율 [% / 시도]")
        for ax in axs[:, 0]:
            ax.set_ylabel(ylab)
        h, lab = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, ncol=len(lab), loc="lower center", bbox_to_anchor=(0.5, -0.04), frameon=False)
        fig.suptitle(f"실험 2. 낙하율 대비 {ylab.split(' [')[0]} (왼쪽 아래일수록 좋음)", x=0.01, ha="left", fontweight="bold", color=TEXT)
        fig.tight_layout()
        save(fig, name)

    # 3. SAC - Rule 8N 리턴 차이의 성분
    P = read("exp2_low", "decomp.csv")
    if P is not None:
        comps = ["성공 +20", "들어올림 +2", "낙하 -10", "힘 비용"]          # 시간 성분은 모든 정책이 16초를 다 써서 항상 0
        col = [S[0], S[4], S[1], S[2]]
        show = [p for p in ("SAC", "Randomized SAC") if p in set(P.policy)]
        fig, axs = plt.subplots(1, len(show), figsize=(6.5 * len(show), 4.6), sharey=True, squeeze=False)
        for ax, pol in zip(axs[0], show):
            g = P[P.policy == pol].set_index("cond").reindex(COND)
            y = np.arange(len(COND))[::-1]
            pos, neg = np.zeros(len(COND)), np.zeros(len(COND))
            for k, cc in zip(comps, col):
                v = g[k].values
                left = np.where(v >= 0, pos, neg)
                ax.barh(y, v, left=left, color=cc, height=0.62, edgecolor="white", linewidth=1, label=k)
                pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
            ax.plot(g.total.values, y, "D", color=TEXT, ms=6, mec="white", label="합계")
            for yi, t in zip(y, g.total.values):
                ax.annotate(f"{t:+.1f}", (max(pos[len(COND) - 1 - yi], t), yi), xytext=(6, 0), textcoords="offset points", va="center",
                            fontsize=8, color=TEXT)
            ax.axvline(0, color=REF, lw=1)
            ax.set_yticks(y, COND, color=TEXT)
            ax.set_title(f"{pol} − Rule 8N")
            ax.set_xlabel("리턴 차이 (성분별)")
            ax.xaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
        h, lab = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, ncol=len(lab), loc="lower center", bbox_to_anchor=(0.5, -0.06), frameon=False)
        fig.tight_layout()
        save(fig, "exp2_decomp.png")


def exp1():
    s = read("exp1_obs")
    if s is None:
        return
    order = ["Optimized heuristic", "A2C-Partial", "A2C-Clean", "A2C-Geometry", "A2C-Full", "BC-Partial (teacher)", "BC-Full (teacher)",
             "Lookahead 1", "Lookahead 3"]
    col = {"Optimized heuristic": GRAYS[1], "A2C-Partial": S[0], "A2C-Clean": S[0], "A2C-Geometry": S[0], "A2C-Full": S[0],
           "BC-Partial (teacher)": S[2], "BC-Full (teacher)": S[2], "Lookahead 1": S[1], "Lookahead 3": S[1]}
    g = s.set_index("name")
    rows = [(n, g.ret[n], g.lo[n], g.hi[n]) for n in order if n in g.index]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(rows) + 1.2))
    dots(ax, rows, [col[r[0]] for r in rows], ref=g.ret.get("Optimized heuristic"))
    ax.set_xlabel("리턴 (mixed, 95% CI)")
    ax.set_title("실험 1. 상위 정책의 관측 정보를 바꿨을 때 (점선 = 튜닝한 규칙)")
    save(fig, "exp1_obs.png")
    c = read("exp1_obs", "curve.csv")
    if c is not None:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for m, cc in zip(("partial", "clean", "geometry", "full"), S):
            r = c[c["mode"] == m].assign(t=lambda x: x.t.astype(int)).sort_values("t")
            if len(r):
                ax.plot(r.t, r.ret, "-o", color=cc, lw=2, ms=6, mec="white", label=m.capitalize())
                ax.fill_between(r.t, r.lo, r.hi, color=cc, alpha=0.12, lw=0)
        ax.set_xlabel("학습한 집기 시도 수")
        ax.set_ylabel("리턴 (검증 시드 50판)")
        ax.grid(True, color=GRID, lw=0.8)
        ax.legend(frameon=False)
        ax.set_title("실험 1. 관측별 A2C 학습 곡선")
        save(fig, "exp1_curve.png")


if __name__ == "__main__":
    exp2()
    exp1()
