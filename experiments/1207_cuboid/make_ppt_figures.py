"""발표 자료(2p~6p)용 그림. results/summary.csv, diffs.csv, logs/monitor에서 직접 읽는다 → figures_ppt/"""
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures_ppt")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#191919",
    "xtick.major.size": 0, "ytick.major.size": 0,
})
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GRAY, HIGHLIGHT = "#9aa5b8", "#8b2a22"
BLUE, ORANGE = "#257de0", "#f47230"

s = pd.read_csv(os.path.join(HERE, "results", "summary.csv"))
main = s[s.cond == "Main"].set_index("policy")


def forest(rows, xlim, title, xlabel, fname, highlight=None, ref=None, note=None):
    """rows: [(라벨, policy)] 위에서 아래 순서. 점 = 평균, 막대 = 95% CI."""
    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(rows) + 1.5), dpi=300)
    n = len(rows)
    for i, (lab, pol) in enumerate(rows):
        y = n - 1 - i
        m, lo, hi = main.loc[pol, ["picks", "picks_lo", "picks_hi"]]
        hl = pol == highlight
        col = HIGHLIGHT if (hl or highlight is None) else GRAY
        ax.hlines(y, lo, hi, color="#6b7280" if highlight is None or hl else GRAY, lw=2, zorder=2)
        ax.vlines([lo, hi], y - 0.13, y + 0.13, color="#6b7280" if highlight is None or hl else GRAY, lw=2, zorder=2)
        ax.scatter(m, y, s=110, color=col, edgecolor="white", linewidth=2, zorder=3)
        ax.text(hi + (xlim[1] - xlim[0]) * 0.02, y, f"{m:.2f}", va="center", fontsize=12,
                color=TEXT, fontweight="bold" if hl else "normal")
        ax.text(hi + (xlim[1] - xlim[0]) * 0.02, y - 0.3, f"95% CI {lo:.2f}~{hi:.2f}", va="center", fontsize=8.5, color=TEXT2)
    if ref is not None:
        ax.axvline(ref[0], color="#999999", lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(ref[0], n - 0.45, ref[1], ha="center", va="bottom", fontsize=9, color=TEXT2)
    ax.set_yticks(range(n), [lab for lab, _ in rows][::-1], fontsize=12)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(*xlim)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=10)
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=14)
    if note:
        fig.text(0.01, 0.01, note, fontsize=8.5, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 2p. 상위 정책 A~D
forest(
    [("A  규칙 · 중심", "A / Rule"), ("B  규칙 · 기하학적 최적 위치", "B / Rule"),
     ("C  규칙 · PPO", "C / Rule"), ("D  PPO · PPO", "D / Rule")],
    xlim=(6.0, 6.65), title="상위 정책별 판당 획득 개수 (물체 선택 · 집기 위치)",
    xlabel="30초 내 평균 획득 개수", fname="p2_grasp_planning.png",
    note="점: 평균, 막대: 95% CI (학습 시드 3 × 평가 300판 bootstrap). 모든 쌍의 차이가 유의하지 않음.",
)

# 3p-a. 하위 제어 알고리즘
forest(
    [("Rule", "HL* / Rule"), ("PPO", "HL* / PPO-R3"), ("SAC", "HL* / SAC-R3"), ("RPPO", "HL* / RPPO-R3")],
    xlim=(5.6, 6.95), title="하위 제어 알고리즘별 판당 획득 개수",
    xlabel="30초 내 평균 획득 개수", fname="p3_algorithm_picks.png",
    highlight="HL* / SAC-R3",
    note="점: 평균, 막대: 95% CI. 같은 학습량(50만 스텝)·행동 공간·보상(R3). SAC − 규칙 = +0.23개 (95% CI +0.09~+0.38).",
)

# 3p-b. 시도당 집기 실패율 vs 낙하율
algos = [("Rule", "HL* / Rule"), ("PPO", "HL* / PPO-R3"), ("SAC", "HL* / SAC-R3"), ("RPPO", "HL* / RPPO-R3")]
fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=300)
w, gap = 0.36, 0.02
for k, (lab, pol) in enumerate(algos):
    miss, drop = main.loc[pol, "miss_rate"] * 100, main.loc[pol, "drop_rate"] * 100
    for dx, v, c in ((-(w + gap) / 2, miss, BLUE), ((w + gap) / 2, drop, ORANGE)):
        ax.bar(k + dx, v, width=w, color=c, zorder=2)
        ax.text(k + dx, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, color=TEXT,
                fontweight="bold" if lab == "SAC" else "normal")
ax.set_xticks(range(len(algos)), [a for a, _ in algos], fontsize=12)
for t in ax.get_xticklabels():
    if t.get_text() == "SAC":
        t.set_fontweight("bold")
ax.set_ylim(0, 24)
ax.set_yticks([0, 5, 10, 15, 20], [f"{v}%" for v in (0, 5, 10, 15, 20)])
ax.spines["left"].set_visible(False)
ax.grid(axis="y", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.bar(0, 0, color=BLUE, label="집기 실패율")
ax.bar(0, 0, color=ORANGE, label="운반 중 낙하율")
ax.legend(loc="upper right", frameon=False, fontsize=10, ncol=2, bbox_to_anchor=(1, 1.13))
ax.set_title("시도당 집기 실패율과 낙하율", loc="left", fontsize=13, color=TEXT, pad=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3_failure_drop.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

SLATE = "#5b6b8a"  # PPO (주인공일 때)


def finish(fig, ax, title, fname, note=None):
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=14)
    if note:
        fig.text(0.01, 0.01, note, fontsize=8.5, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 4p-a. PPO 학습량별 평가 성능 (200만 학습 실행의 중간 저장 모델)
ck = [(0.5, "HL* / PPO-R3 0.5M"), (1.0, "HL* / PPO-R3 1M"), (1.5, "HL* / PPO-R3 1.5M"), (2.0, "HL* / PPO-R3 2M")]
fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=300)
for val, lab, col in ((main.loc["HL* / SAC-R3", "picks"], "SAC 50만 스텝", HIGHLIGHT),
                      (main.loc["HL* / Rule", "picks"], "규칙", "#888888")):
    ax.axhline(val, color=col, lw=1.5, ls=(0, (5, 3)), zorder=1)
    ax.text(2.27, val, f"{lab}\n{val:.2f}", va="center", fontsize=10, color=TEXT)
lo_s, hi_s = main.loc["HL* / SAC-R3", ["picks_lo", "picks_hi"]]
ax.axhspan(lo_s, hi_s, color=HIGHLIGHT, alpha=0.07, lw=0, zorder=0)
xs = [x for x, _ in ck]
ms = [main.loc[p, "picks"] for _, p in ck]
ax.plot(xs, ms, color=SLATE, lw=2, zorder=3)
for x, p in ck:
    m, lo, hi = main.loc[p, ["picks", "picks_lo", "picks_hi"]]
    ax.vlines(x, lo, hi, color=SLATE, lw=1.5, zorder=2)
    ax.hlines([lo, hi], x - 0.04, x + 0.04, color=SLATE, lw=1.5, zorder=2)
    ax.scatter(x, m, s=80, color=SLATE, edgecolor="white", linewidth=2, zorder=4)
    ax.text(x + 0.07, m - 0.045, f"{m:.2f}", va="center", fontsize=10.5, color=TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
ax.text(0.5, main.loc[ck[0][1], "picks_hi"] + 0.03, "PPO", fontsize=11, color=SLATE, fontweight="bold", ha="center")
ax.set_xlim(0.3, 2.25)
ax.set_xticks(xs, ["50만", "100만", "150만", "200만"], fontsize=11)
ax.set_xlabel("PPO 학습량 (제어 스텝)", color=TEXT2, fontsize=10)
ax.set_ylim(5.7, 6.85)
ax.set_yticks([5.8, 6.0, 6.2, 6.4, 6.6, 6.8])
ax.grid(axis="y", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_ylabel("판당 획득 개수", color=TEXT2, fontsize=10)
finish(fig, ax, "PPO 학습량에 따른 판당 획득 개수", "p4_ppo_steps.png",
       note="점: 평균, 막대: 95% CI. PPO 점은 200만 스텝 학습 실행의 중간 저장 모델. 200만 − 50만 = +0.01개 (95% CI −0.21~+0.27).")

# 4p-b. 학습 곡선 (학습 중 확률적 행동, 시드 3개 평균 + 범위)
import glob  # noqa: E402

import numpy as np  # noqa: E402


def curves(prefix, grid):
    Y = []
    for d in sorted(glob.glob(os.path.join(HERE, "logs", "monitor", f"{prefix}_s*"))):
        fs = glob.glob(os.path.join(d, "*.monitor.csv"))
        if not fs:
            continue
        q = pd.concat([pd.read_csv(f, skiprows=1) for f in fs]).sort_values("t")
        q["steps"] = q.l.cumsum()
        y = q.succ.rolling(200, min_periods=20).mean()
        ok = y.notna()
        g = grid[grid <= q.steps.max()]
        Y.append(np.interp(g, q.steps[ok], y[ok]))
    n = min(len(y) for y in Y)
    Y = np.array([y[:n] for y in Y])
    return grid[:n], Y.mean(0), Y.min(0), Y.max(0), len(Y)


fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=300)
for prefix, lab, col in (("ppo2M_R3", "PPO", SLATE), ("sac_R3", "SAC", HIGHLIGHT)):
    g, m, lo, hi, k = curves(prefix, np.arange(20000, 2_000_001, 10000))
    ax.fill_between(g / 1e6, lo, hi, color=col, alpha=0.15, lw=0)
    ax.plot(g / 1e6, m, color=col, lw=2)
    ax.text(g[-1] / 1e6 + 0.03, m[-1], lab, va="center", fontsize=11, color=col, fontweight="bold")
ax.axvline(0.5, color="#999999", lw=1, ls=(0, (4, 3)))
ax.text(0.52, 3.15, "SAC 학습 종료 (50만)", fontsize=9, color=TEXT2)
ax.set_xlim(0, 2.15)
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "50만", "100만", "150만", "200만"], fontsize=11)
ax.set_xlabel("제어 스텝", color=TEXT2, fontsize=10)
ax.set_ylim(3, 7)
ax.grid(axis="y", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_ylabel("판당 획득 개수 (학습 중)", color=TEXT2, fontsize=10)
finish(fig, ax, "학습 곡선: PPO 200만 스텝 vs SAC 50만 스텝", "p4_learning_curve.png",
       note="선: 시드 3개 평균 (200판 이동 평균), 띠: 시드 간 범위. 학습 중 확률적 행동 기준이라 평가값과 다를 수 있음.")

# 5p. 보상별 시도당 실패율·낙하율 + 판당 시도 수 (SAC, 상위 A)
rw = [("R1", "HL* / SAC-R1"), ("R2", "HL* / SAC-R2"), ("R3", "HL* / SAC-R3"), ("R4", "HL* / SAC-R4")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=300, gridspec_kw={"width_ratios": [1.7, 1]})
for k, (lab, pol) in enumerate(rw):
    miss, drop = main.loc[pol, "miss_rate"] * 100, main.loc[pol, "drop_rate"] * 100
    for dx, v, c in ((-(w + gap) / 2, miss, BLUE), ((w + gap) / 2, drop, ORANGE)):
        a1.bar(k + dx, v, width=w, color=c, zorder=2)
        a1.text(k + dx, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, color=TEXT)
    att = main.loc[pol, "attempts"]
    a2.bar(k, att, width=0.6, color=SLATE, zorder=2)
    a2.text(k, att + 0.2, f"{att:.1f}", ha="center", va="bottom", fontsize=10, color=TEXT)
a1.bar(0, 0, color=BLUE, label="집기 실패율")
a1.bar(0, 0, color=ORANGE, label="운반 중 낙하율")
a1.legend(loc="upper right", frameon=False, fontsize=10, ncol=2, bbox_to_anchor=(1, 1.02))
a1.set_ylim(0, 24)
a1.set_yticks([0, 5, 10, 15, 20], [f"{v}%" for v in (0, 5, 10, 15, 20)])
a1.set_title("시도당 집기 실패율과 낙하율", loc="left", fontsize=13, color=TEXT, pad=14)
a2.set_ylim(0, 12)
a2.set_yticks([0, 3, 6, 9, 12])
a2.set_title("판당 집기 시도 수", loc="left", fontsize=13, color=TEXT, pad=14)
for a in (a1, a2):
    a.set_xticks(range(len(rw)), [r for r, _ in rw], fontsize=12)
    a.grid(axis="y", color=GRID, lw=1)
    a.set_axisbelow(True)
fig.text(0.01, 0.01, "R1 성공만 (+20) · R2 + 실패 −10 · R3 + 실패 −10, 낙하 −5 · R4 + 실패 −5, 낙하 −5. 판당 획득 개수는 네 보상 간 유의한 차이 없음.",
         fontsize=8.5, color=TEXT2, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(OUT, "p5_reward_ablation.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# 6p. 조건별 SAC-R3 − 규칙 차이 (95% CI, 같은 평가 판끼리 짝지은 bootstrap)
dd = pd.read_csv(os.path.join(HERE, "results", "diffs.csv"))
dd = dd[(dd.val == "succ") & (dd.A == "HL* / SAC-R3") & (dd.B == "HL* / Rule")].set_index("cond")
conds = [("Main", "Main (학습 환경)"), ("New layout", "New Layout"), ("Unseen shapes", "Unseen Shapes"), ("Cubes", "Cubes"),
         ("High density", "High Density"), ("Heavy", "Heavy"), ("Slippery", "Slippery"), ("Noisy+occluded", "Noisy + Occluded")]
fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
n = len(conds)
for i, (c, lab) in enumerate(conds):
    y = n - 1 - i
    r = dd.loc[c]
    sig = r.lo > 0 or r.hi < 0
    big = c in ("Heavy", "Slippery")
    col = HIGHLIGHT if big else ("#6b7280" if sig else GRAY)
    ax.hlines(y, r.lo, r.hi, color=col, lw=2, zorder=2)
    ax.vlines([r.lo, r.hi], y - 0.13, y + 0.13, color=col, lw=2, zorder=2)
    ax.scatter(r["diff"], y, s=100, color=col, edgecolor="white", linewidth=2, zorder=3)
    rb, ra = s[(s.cond == c) & (s.policy == "HL* / Rule")].picks.iloc[0], s[(s.cond == c) & (s.policy == "HL* / SAC-R3")].picks.iloc[0]
    ax.text(r.hi + 0.03, y, f"{r['diff']:+.2f}", va="center", fontsize=11.5, color=TEXT, fontweight="bold" if big else "normal")
    ax.text(1.68, y, f"{rb:.2f} → {ra:.2f}", va="center", ha="right", fontsize=9, color=TEXT2)
ax.text(1.68, n - 0.35, "규칙 → SAC-R3", va="bottom", ha="right", fontsize=9, color=TEXT2)
ax.axvline(0, color="#555555", lw=1.2, zorder=1)
ax.axhline(n - 1.5, color=GRID, lw=1)
ax.set_yticks(range(n), [lab for _, lab in conds][::-1], fontsize=11.5)
ax.set_ylim(-0.6, n - 0.3)
ax.set_xlim(-0.4, 1.7)
ax.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0, 1.25])
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_xlabel("SAC-R3 − 규칙 (판당 획득 개수 차이)", color=TEXT2, fontsize=10)
finish(fig, ax, "조건별 SAC-R3의 규칙 대비 개선 (추가 학습 없음)", "p6_generalization.png",
       note="점: 차이 평균, 막대: 95% CI (같은 평가 판끼리 짝지은 bootstrap). 연회색: CI가 0을 포함(유의하지 않음), 진회색·빨강: 유의.")
print("saved to", OUT)
