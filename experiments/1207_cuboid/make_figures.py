"""그림.   python make_figures.py  -> figures/*.png  (있는 결과만 그린다. analysis.py 를 먼저 실행)"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
for f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Sans CJK JP", "UnDotum"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#999999", "axes.axisbelow": True,
                     "font.size": 9, "axes.titlesize": 10, "legend.frameon": False})
S1, S2, S3, S4, S5, S6, S7 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
GRAY, DARK = "#9c9c9c", "#555555"


def rd(name):
    f = os.path.join(RES, name)
    return pd.read_csv(f) if os.path.exists(f) else None


def js(name):
    f = os.path.join(RES, name)
    return json.load(open(f)) if os.path.exists(f) else None


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def bars(ax, g, colors, title, xlabel="판당 성공 개수 (30초)"):
    y = np.arange(len(g))[::-1]
    ax.barh(y, g.picks, color=colors, height=0.68, xerr=[g.picks - g.picks_lo, g.picks_hi - g.picks],
            error_kw=dict(ecolor="#333333", lw=0.8, capsize=2))
    for yi, v, h in zip(y, g.picks, g.picks_hi):
        ax.text(h + 0.04, yi, f"{v:.2f}", va="center", fontsize=8, color="#333333")
    lo = max(0, g.picks_lo.min() - 0.6)
    ax.set_xlim(lo, g.picks_hi.max() + 0.35)
    ax.set_yticks(y, g.index)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def rate_bars(ax, g, cols, labels, colors, title):
    y = np.arange(len(g))[::-1]
    h = 0.8 / len(cols)
    for k, (c, lab, col) in enumerate(zip(cols, labels, colors)):
        ax.barh(y + (len(cols) / 2 - k - 0.5) * h, g[c] * 100, height=h, color=col, label=lab)
    ax.set_yticks(y, g.index)
    ax.set_xlabel("시도당 비율 [%]")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)


# ------------------------------------------------------------------------------------------ 예비 실험
a, b = rd("pilot_single.csv"), rd("pilot_pile.csv")
if a is not None and b is not None:
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    av = a[a.valid].copy()
    av["hard"] = pd.qcut(av.m / av.mu, 3, labels=["쉬움", "중간", "어려움"])
    t = av.pivot_table(index="F", columns="hard", values="succ", observed=True)
    for c, col in zip(t.columns, (S3, S4, S2)):
        axs[0].plot(t.index, t[c] * 100, "o-", color=col, label=f"질량/마찰 {c}")
    axs[0].set_xlabel("집게 힘 [N]")
    axs[0].set_ylabel("성공률 [%]")
    axs[0].set_title("(a) 물체 1개: 힘에 따른 성공률 (물리 검증)")
    axs[0].legend(fontsize=8)
    bv = b[b.valid].copy()
    pos = np.where(bv.j == 4, "가운데", np.where(np.abs(np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]))[bv.j].sum(1) == 1,
                                                  "변", "모서리"))
    bv["pos"] = pos
    g = bv.groupby(["seed", "obj"])
    vals = [bv[bv.pos == "가운데"].succ.mean(), g.succ.mean().mean(), g.succ.max().mean()]
    a10 = a[(a.F == 10) & a.valid]
    vals1 = [a10[a10.j == 4].succ.mean(), a10.groupby("seed").succ.mean().mean(), a10.groupby("seed").succ.max().mean()]
    x = np.arange(3)
    axs[1].bar(x - 0.2, np.array(vals1) * 100, 0.38, color=GRAY, label="물체 1개")
    axs[1].bar(x + 0.2, np.array(vals) * 100, 0.38, color=S1, label="적재 더미 (첫 결정)")
    for xi, v1, v in zip(x, vals1, vals):
        axs[1].text(xi - 0.2, v1 * 100 + 1, f"{v1 * 100:.0f}", ha="center", fontsize=8)
        axs[1].text(xi + 0.2, v * 100 + 1, f"{v * 100:.0f}", ha="center", fontsize=8)
    axs[1].set_xticks(x, ["가운데 후보", "유효 후보 평균", "가장 좋은 후보\n(사후, 상한)"])
    axs[1].set_ylabel("성공률 [%]")
    axs[1].set_ylim(0, 108)
    axs[1].set_title("(b) 같은 장면에서 후보만 바꿨을 때 (10N)")
    axs[1].legend(fontsize=8, loc="lower left")
    bins = [-0.01, 0.01, 0.5, 1.5, 3, 100]
    lab = ["0", "0~0.5", "0.5~1.5", "1.5~3", ">3"]
    bv["bq"] = pd.cut(bv.block, bins, labels=lab)
    t = bv.groupby("bq", observed=True).agg(succ=("succ", "mean"), miss=("miss", "mean"), n=("succ", "size"))
    axs[2].bar(range(len(t)), t.succ * 100, color=S1, label="성공")
    axs[2].bar(range(len(t)), t.miss * 100, bottom=t.succ * 100, color=S2, label="집기 실패")
    for k, n in enumerate(t.n):
        axs[2].text(k, 102, f"n={n}", ha="center", fontsize=7, color=DARK)
    axs[2].set_xticks(range(len(t)), t.index)
    axs[2].set_xlabel("관측한 발 막힘 (후보의 발 4개 합, 3cm 단위)")
    axs[2].set_ylabel("[%]")
    axs[2].set_ylim(0, 110)
    axs[2].set_title("(c) 더미: 관측한 막힘과 결과")
    axs[2].legend(fontsize=8, loc="lower left")
    save(fig, "pilot.png")

s = rd("summary.csv")
hl = js("hl_choice.json")
low = js("low_choice.json")
if s is not None:
    m = s[s.cond == "Main"].set_index("policy")
    # ---------------------------------------------------------------------------------- 실험 1
    o1 = [p for p in ("A / Rule", "B / Rule", "C / Rule", "D / Rule") if p in m.index]
    if o1:
        g = m.loc[o1]
        names = {"A / Rule": "A 규칙·가운데", "B / Rule": "B 규칙·기하 최적 위치", "C / Rule": "C 규칙 물체·PPO 위치", "D / Rule": "D PPO 물체·PPO 위치"}
        g.index = [names[p] for p in g.index]
        fig, axs = plt.subplots(1, 3, figsize=(14, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
        bars(axs[0], g, [GRAY, DARK, S1, S7][:len(g)], "실험 1: 30초 안에 뽑은 물체 수 (95% CI)")
        rate_bars(axs[1], g, ["miss_rate", "drop_rate"], ["집기 실패", "운반 중 낙하"], [S2, S4], "시도당 실패 비율")
        y = np.arange(len(g))[::-1]
        axs[2].barh(y, g.time_per_pick, color=[GRAY, DARK, S1, S7][:len(g)], height=0.68)
        for yi, v, off in zip(y, g.time_per_pick, g.off_frac):
            axs[2].text(v + 0.05, yi, f"{v:.2f}s · 가운데 아님 {off * 100:.0f}%", va="center", fontsize=8)
        axs[2].set_yticks(y, g.index)
        axs[2].set_xlim(0, g.time_per_pick.max() * 1.7)
        axs[2].set_title("물체 1개당 시간, 가운데가 아닌 후보 비율")
        axs[2].grid(axis="y", visible=False)
        save(fig, "exp1.png")

    # ---------------------------------------------------------------------------------- 실험 2
    o2 = [f"HL* / {x}" for x in ("Rule", "PPO-R3", "SAC-R3", "RPPO-R3") if f"HL* / {x}" in m.index]
    if len(o2) > 1:
        g = m.loc[o2].copy()
        g.index = [p.split(" / ")[1].replace("-R3", "") for p in g.index]
        cols = {"Rule": DARK, "PPO": S1, "SAC": S2, "RPPO": S7}
        fig, axs = plt.subplots(1, 3, figsize=(14, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1, 1.3]))
        bars(axs[0], g, [cols[p] for p in g.index], f"실험 2: 운반 제어 (상위 = {hl['name'] if hl else ''}, 보상 R3)")
        rate_bars(axs[1], g, ["miss_rate", "drop_rate"], ["집기 실패", "운반 중 낙하"], [S2, S4], "시도당 실패 비율")
        ph = ["t_APPROACH", "t_DESCEND", "t_CLOSE", "t_LIFT", "t_TRANSPORT", "t_LOWER", "t_RELEASE"]
        att = g.attempts
        left = np.zeros(len(g))
        y = np.arange(len(g))[::-1]
        for c, col in zip(ph, (S1, S3, S4, S5, S2, S7, GRAY)):
            v = g[c] / att
            axs[2].barh(y, v, left=left, color=col, height=0.6, label=c[2:])
            left += v
        axs[2].set_yticks(y, g.index)
        axs[2].set_xlabel("시도당 단계별 시간 [s]")
        axs[2].set_title("단계별 시간")
        axs[2].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
        axs[2].grid(axis="y", visible=False)
        save(fig, "exp2.png")

    # ---------------------------------------------------------------------------------- 실험 3
    if low:
        n = {"ppo": "PPO", "sac": "SAC"}[low["algo"]]
        o3 = [f"HL* / {n}-{r}" for r in ("R1", "R2", "R3", "R4") if f"HL* / {n}-{r}" in m.index]
        if len(o3) > 1:
            g = m.loc[o3 + (["HL* / Rule"] if "HL* / Rule" in m.index else [])].copy()
            lab = {"R1": "R1 성공만", "R2": "R2 + 실패 −10", "R3": "R3 + 실패 −10, 낙하 −5", "R4": "R4 + 실패 −5, 낙하 −5"}
            g.index = [f"{n} {lab[p[-2:]]}" if p != "HL* / Rule" else "규칙 (참고)" for p in g.index]
            cl = [S1, S2, S3, S4, DARK][:len(g)]
            fig, axs = plt.subplots(1, 3, figsize=(14, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
            bars(axs[0], g, cl, f"실험 3: 보상 함수 ({n})")
            rate_bars(axs[1], g, ["miss_rate", "drop_rate"], ["집기 실패", "운반 중 낙하"], [S2, S4], "시도당 실패 비율")
            y = np.arange(len(g))[::-1]
            axs[2].barh(y, g.attempts, color=cl, height=0.68)
            for yi, v, t in zip(y, g.attempts, g.time_per_pick):
                axs[2].text(v + 0.1, yi, f"{v:.1f}번 · 1개당 {t:.2f}s", va="center", fontsize=8)
            axs[2].set_yticks(y, g.index)
            axs[2].set_xlim(0, g.attempts.max() * 1.6)
            axs[2].set_title("판당 시도 횟수")
            axs[2].grid(axis="y", visible=False)
            save(fig, "exp3.png")

    # ---------------------------------------------------------------------------------- 실험 4
    conds = ["Main", "New layout", "Unseen shapes", "Cubes", "High density", "Heavy", "Slippery", "Noisy+occluded"]
    t = s.pivot_table(index="policy", columns="cond", values="picks")
    rows = [p for p in t.index if t.loc[p].notna().sum() >= 6 and not (p == "HL* / Rule" and hl and hl["name"] == "A")]
    rows = [p for p in rows if p != "HL* / PPO-R3 2M"] + [p for p in rows if p == "HL* / PPO-R3 2M"]
    if rows:
        cs = [c for c in conds if c in t.columns]
        t = t.loc[rows, cs]
        fr = s.pivot_table(index="policy", columns="cond", values="frac").loc[rows, cs]
        fig, ax = plt.subplots(figsize=(11, 0.5 * len(t) + 1.4))
        z = t.values - t.values.mean(0, keepdims=True)
        ax.imshow(z, cmap="RdBu", vmin=-np.abs(z).max(), vmax=np.abs(z).max(), aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.values[i, j]:.2f}\n{fr.values[i, j] * 100:.0f}%", ha="center", va="center", fontsize=7.5)
        ax.set_xticks(range(len(cs)), cs, rotation=20)
        ax.set_yticks(range(len(t)), t.index)
        ax.grid(False)
        ax.set_title("실험 4: 조건별 판당 성공 개수 (아래: 제거율). 색 = 같은 조건의 평균보다 많음(파랑)/적음(빨강)")
        save(fig, "exp4.png")

# ------------------------------------------------------------------------------------------ 추가: PPO 장기 학습
if s is not None:
    m = s[s.cond == "Main"].set_index("policy")
    xs = [(0.5, "HL* / PPO-R3 0.5M"), (1.0, "HL* / PPO-R3 1M"), (1.5, "HL* / PPO-R3 1.5M"), (2.0, "HL* / PPO-R3 2M")]
    xs = [(x, p) for x, p in xs if p in m.index]
    if len(xs) >= 2:
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
        x = np.array([a for a, _ in xs])
        g = m.loc[[p for _, p in xs]]
        axs[0].errorbar(x, g.picks, yerr=[g.picks - g.picks_lo, g.picks_hi - g.picks], fmt="o-", color=S1, capsize=3, label="PPO (200만 스텝 학습의 중간 저장)")
        if "HL* / PPO-R3" in m.index:
            axs[0].plot([0.5], [m.loc["HL* / PPO-R3", "picks"]], "s", color=S1, mfc="white", label="PPO (본 실험, 50만)")
        for p, col, lab in (("HL* / SAC-R3", S2, "SAC 50만"), ("HL* / Rule", DARK, "튜닝한 규칙")):
            if p in m.index:
                axs[0].axhline(m.loc[p, "picks"], color=col, ls="--", lw=1)
                axs[0].axhspan(m.loc[p, "picks_lo"], m.loc[p, "picks_hi"], color=col, alpha=0.08)
                axs[0].text(2.05, m.loc[p, "picks"], lab, color=col, va="center", fontsize=8)
        axs[0].set_xlabel("PPO 학습량 [백만 제어 스텝]")
        axs[0].set_ylabel("판당 성공 개수 (95% CI)")
        axs[0].set_title("PPO 학습량에 따른 성능 (Main, 300판 x 시드 3)")
        axs[0].set_xlim(0.3, 2.4)
        axs[0].legend(fontsize=8, loc="lower right")
        for d in sorted(glob.glob(os.path.join(HERE, "logs", "monitor", "ppo2M_R3_s*"))) + sorted(glob.glob(os.path.join(HERE, "logs", "monitor", "sac_R3_s*"))):
            fs = glob.glob(os.path.join(d, "*.monitor.csv"))
            if not fs:
                continue
            q = pd.concat([pd.read_csv(f, skiprows=1) for f in fs]).sort_values("t")
            q["steps"] = q.l.cumsum()
            sac = "sac_" in d
            axs[1].plot(q.steps / 1e6, q.succ.rolling(200, min_periods=20).mean(), color=S2 if sac else S1, lw=1, alpha=0.8,
                        label=("SAC" if sac else "PPO") if d.endswith("s0") else None)
        axs[1].set_xlabel("제어 스텝 [백만]")
        axs[1].set_ylabel("판당 성공 개수 (학습 중, 200판 이동 평균)")
        axs[1].set_title("학습 곡선: PPO 200만 vs SAC 50만")
        axs[1].legend(fontsize=8, loc="lower right")
        save(fig, "ppo_long.png")

# ------------------------------------------------------------------------------------------ 학습 곡선
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
drawn = False
for mode, col in (("C", S1), ("D", S7)):
    for f in sorted(glob.glob(os.path.join(HERE, "models", f"hl_{mode}_s*.csv"))):
        d = pd.read_csv(f)
        if len(d) > 20:
            axs[0].plot(d.t, d.succ.rolling(200, min_periods=20).mean(), color=col, lw=1, alpha=0.8,
                        label=f"{mode}" if f.endswith("s0.csv") else None)
            drawn = True
axs[0].set_xlabel("집기 시도 수")
axs[0].set_ylabel("판당 성공 개수 (200판 이동 평균)")
axs[0].set_title("상위 PPO 학습 곡선")
axs[0].legend()
for algo, col in (("ppo", S1), ("sac", S2), ("rppo", S7)):
    for d in sorted(glob.glob(os.path.join(HERE, "logs", "monitor", f"{algo}_R3_s*"))):
        fs = glob.glob(os.path.join(d, "*.monitor.csv"))
        if not fs:
            continue
        x = pd.concat([pd.read_csv(f, skiprows=1) for f in fs]).sort_values("t")
        x["steps"] = x.l.cumsum()
        axs[1].plot(x.steps, x.succ.rolling(200, min_periods=20).mean(), color=col, lw=1, alpha=0.8,
                    label=algo.upper() if d.endswith("s0") else None)
        drawn = True
axs[1].set_xlabel("제어 스텝 (4개 환경 합)")
axs[1].set_ylabel("판당 성공 개수 (200판 이동 평균)")
axs[1].set_title("하위 운반 제어 학습 곡선 (R3)")
axs[1].legend()
if drawn:
    save(fig, "learning_curves.png")
else:
    plt.close(fig)
