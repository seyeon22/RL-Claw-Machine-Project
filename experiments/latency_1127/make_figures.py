"""
관측 지연 실험 그림 (figures/*.png). results/*.csv, select/*.csv 만 읽는다 (시뮬레이션 없음).
    python experiments/latency_1127/make_figures.py
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SEL = os.path.join(HERE, "select")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

# 모델(엔티티)별 고정 색 (기본 범주 팔레트 순서) / 지연 범위 Easy·Medium 은 파랑 단계, 참고는 회색
STYLE = {
    "rd_hard": ("#257de0", "-", "RandomDelay Hard U(0,200), 4f"),
    "history": ("#f47230", "-", "Fixed 50ms, 4f (History)"),
    "pred_hand": ("#00b894", "-", "Predictive (gripper motion), 1f"),
    "rule": ("#f2a600", "-", "Rule F=6 (no ball position)"),
    "da_hard": ("#ee7fac", "-", "DelayAware, 4f"),
    "rd_hard_p1": ("#008a17", "-", "RandomDelay Hard, 1f"),
    "jit_hard": ("#6a4ce2", "-", "Jitter-trained (per frame), 4f"),
    "pred_cv": ("#ec4647", "-", "Predictive (const. velocity), 1f"),
    "rd_easy": ("#9dc8f7", "-", "RandomDelay Easy U(0,50), 4f"),
    "rd_med": ("#519ced", "-", "RandomDelay Medium U(0,100), 4f"),
    "partial": ("#9c9c9c", "--", "Fixed 50ms, 1f (Partial)"),
    "da_hard_p1": ("#ee7fac", "--", "DelayAware, 1f"),
    "noise_only": ("#9c9c9c", ":", "NoDelay-trained (0ms), 1f"),
    "rule_react": ("#c8c8c8", "--", "Rule + reactive"),
}
FIXED = [0, 25, 50, 100, 150, 200, 300]


def _bar_ends(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_verify():
    p = os.path.join(RES, "verify_intervention.csv")
    if not os.path.exists(p):
        return
    se = pd.read_csv(os.path.join(RES, "verify_sensor_error.csv"))
    m = pd.read_csv(p)
    m["model"] = m.policy.str.replace(r" s\d+$", "", regex=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax = axes[0]
    for ph, col in (("TRANSPORT", "#257de0"), ("LIFT", "#f47230"), ("DESCEND", "#00b894")):
        d = se[se.phase == ph].sort_values("delay_ms")
        ax.plot(d.delay_ms, d.err_mean_mm, "-o", color=col, lw=2, ms=5, label=ph)
    ax.axhline(5 * np.sqrt(3) * 0.92, color=TEXT2, lw=1, ls=":")
    ax.text(200, 10, "noise level (σ=5mm, 3 axes)", color=TEXT2, fontsize=8, ha="right")
    ax.set_xlabel("observation delay [ms]")
    ax.set_ylabel("|measured − true| ball position [mm]")
    ax.set_title("A. Sensor error is mostly lag, not noise")
    ax.legend(frameon=False, fontsize=8)
    _bar_ends(ax)
    ax = axes[1]
    conds = ["delay=50ms (train)", "delay=0ms", "delay=0ms + lag approx 50ms"]
    cl = {"delay=50ms (train)": "#f47230", "delay=0ms": "#9c9c9c", "delay=0ms + lag approx 50ms": "#257de0"}
    labs = {"delay=50ms (train)": "50ms (trained)", "delay=0ms": "0ms",
            "delay=0ms + lag approx 50ms": "0ms + lag offset only"}
    models = ["SAC-Partial", "SAC-History", "SAC-Grasp"]
    w = 0.26
    for j, c in enumerate(conds):
        for i, mo in enumerate(models):
            d = m[(m.model == mo) & (m.cond == c)]
            x = i + (j - 1) * w
            # 축이 0 에서 시작하지 않으므로 막대 대신 평균 가로선 + 시드 점
            ax.hlines(d.ret.mean(), x - w / 2 + 0.02, x + w / 2 - 0.02, color=cl[c], lw=3,
                      label=labs[c] if i == 0 else None)
            ax.scatter(np.full(len(d), x), d.ret, s=22, color=cl[c], edgecolor="white", lw=1, zorder=3)
    ax.set_xticks(range(3), models)
    ax.set_ylim(95, 128)
    ax.set_ylabel("return (100 eval episodes)\nline = mean, dots = train seeds")
    ax.set_title("B. Restoring only the lag offset restores performance")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    _bar_ends(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lat_verify.png"))
    plt.close(fig)


def _curve(ax, g, per, models, title):
    for mo in models:
        d = g[g.model == mo]
        if not len(d):
            continue
        col, ls, lab = STYLE[mo]
        xs, ys, lo, hi = [], [], [], []
        for ms in FIXED:
            r = d[d.cond == f"fixed {ms}ms"]
            if len(r):
                xs.append(ms)
                ys.append(float(r.ret.iloc[0]))
                pr = per[(per.model == mo) & (per.cond == f"fixed {ms}ms")].ret
                lo.append(pr.min())
                hi.append(pr.max())
        ax.plot(xs, ys, ls, color=col, lw=2, marker="o", ms=4, label=lab)
        if mo not in ("rule", "rule_react"):
            ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
    ax.axvspan(200, 300, color=GRID, alpha=0.5, lw=0)
    ax.text(250, ax.get_ylim()[0] + 2 if ax.get_ylim()[0] > 0 else 2, "untrained\nfor all", ha="center",
            color=TEXT2, fontsize=8)
    ax.set_xticks(FIXED)
    ax.set_xlabel("fixed observation delay at test [ms]")
    ax.set_ylabel("return (mean of 3 train seeds, band = min–max)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    _bar_ends(ax)


def fig_latency():
    p = os.path.join(RES, "latency_summary.csv")
    if not os.path.exists(p):
        return
    g = pd.read_csv(p)
    per = pd.read_csv(os.path.join(RES, "latency_per_seed.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    _curve(axes[0], g, per, ["history", "partial", "rd_easy", "rd_med", "rd_hard", "rule"],
           "A. Fixed-delay training vs random-delay training")
    _curve(axes[1], g, per, ["rd_hard", "rd_hard_p1", "da_hard", "da_hard_p1", "jit_hard", "pred_cv",
                             "pred_hand", "noise_only"], "B. Variants trained with U(0,200)ms")
    lo = max(0, min(ax.get_ylim()[0] for ax in axes))
    for ax in axes:
        ax.set_ylim(lo, 130)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lat_fixed_curve.png"))
    plt.close(fig)

    # 히트맵: 모델 x 조건
    piv = g.pivot(index="model", columns="cond", values="ret")
    cols = [c for c in [f"fixed {m}ms" for m in FIXED] + ["episode U(0,50)", "episode U(0,100)", "episode U(0,200)",
                                                          "frame U(0,100)", "frame U(0,200)", "frame U(0,300)"]
            if c in piv.columns]
    order = [m for m in ["partial", "history", "rd_easy", "rd_med", "rd_hard", "rd_hard_p1", "da_hard", "da_hard_p1",
                         "jit_hard", "pred_cv", "pred_hand", "noise_only", "rule", "rule_react"] if m in piv.index]
    piv = piv.loc[order, cols]
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(order) + 1.6))
    vals = piv.values
    vmin = 90
    im = ax.imshow(np.clip(vals, vmin, None), cmap="Blues", vmin=vmin, vmax=np.nanmax(vals), aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            dark = (v - vmin) / (np.nanmax(vals) - vmin) > 0.55
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if dark else TEXT)
    ax.set_xticks(range(len(cols)), [c.replace("episode ", "ep ").replace("frame ", "fr ") for c in cols],
                  rotation=35, ha="right")
    ax.set_yticks(range(len(order)), [STYLE[m][2] for m in order])
    ax.set_title("Return by model and test delay condition (colour clipped at 90)")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lat_heatmap.png"))
    plt.close(fig)


def fig_paired():
    p = os.path.join(RES, "latency_paired.csv")
    if not os.path.exists(p):
        return
    pr = pd.read_csv(p)
    conds = ["fixed 50ms", "episode U(0,200)", "frame U(0,200)", "fixed 300ms"]
    descs = [d for d in ["RQ4: RandomDelay - Fixed (History)", "RandomDelay - Fixed (1 frame)",
                         "History value under random delay", "DelayAware - RandomDelay (4 frames)",
                         "DelayAware - RandomDelay (1 frame)", "Jitter-trained - episode-trained",
                         "Predictive(gripper) - Partial", "Predictive(gripper) - History",
                         "Predictive(cv) - Partial", "Predictive(gripper) - NoDelay"] if d in set(pr.desc)]
    fig, axes = plt.subplots(1, len(conds), figsize=(15, 0.45 * len(descs) + 1.8), sharey=True)
    cols = ["#257de0", "#f47230", "#00b894"]
    for ax, cn in zip(axes, conds):
        d = pr[pr.cond == cn]
        for i, de in enumerate(descs):
            for s in range(3):
                r = d[(d.desc == de) & (d.seed == s)]
                if not len(r):
                    continue
                y = i + (s - 1) * 0.22
                ax.plot([r.lo.iloc[0], r.hi.iloc[0]], [y, y], color=cols[s], lw=1.6)
                ax.plot(r["diff"].iloc[0], y, "o", color=cols[s], ms=4.5, label=f"train seed {s}" if i == 0 else None)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(cn)
        ax.set_xlabel("paired return difference (95% CI)")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(descs)), descs)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lat_paired.png"))
    plt.close(fig)


def fig_probe():
    p = os.path.join(RES, "probe_delay_r2.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ins = list(dict.fromkeys(d.inputs))
    w = 0.38
    for j, (mo, col) in enumerate((("ridge", "#257de0"), ("mlp", "#f47230"))):
        r = d[d.model == mo].set_index("inputs").loc[ins]
        x = np.arange(len(ins)) + (j - 0.5) * w
        ax.bar(x, r.r2_step.clip(lower=0), w - 0.04, color=col, label=f"{mo} (per step)")
        ax.scatter(x, r.r2_episode_mean.clip(lower=0), marker="D", s=22, color=TEXT, zorder=3,
                   label="episode-mean prediction" if j == 0 else None)
    ax.set_xticks(range(len(ins)), ins, fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² for true delay (5-fold CV)")
    ax.set_title("Can the current delay be read from the observations? (carry steps)")
    ax.legend(frameon=False, fontsize=8)
    _bar_ends(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lat_probe_delay.png"))
    plt.close(fig)


def fig_hl():
    p = os.path.join(SEL, "hl_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    ep = pd.read_csv(os.path.join(SEL, "hl_episodes.csv"))
    lows = [lo for lo in ("sac_grasp", "rule_servo") if lo in set(s.low)]
    fig, axes = plt.subplots(1, len(lows), figsize=(6.2 * len(lows), 3.8), sharey=True, squeeze=False)
    for ax, lo in zip(axes[0], lows):
        d = s[s.low == lo].copy()
        d["grp"] = d.label.str.replace(r"PPO-HL\[(\w+?)_s(\d)\]", r"PPO-HL[\1]", regex=True)
        base = ["nearest", "random", "score-first", "value rule (calibrated)"]
        ppo = sorted(x for x in d.grp.unique() if x.startswith("PPO"))
        order = base + ppo
        cmap = {"nearest": "#9c9c9c", "random": "#c8c8c8", "score-first": "#f2a600",
                "value rule (calibrated)": "#f47230"}
        for i, gname in enumerate(order):
            r = d[d.grp == gname]
            if not len(r):
                continue
            col = cmap.get(gname, "#257de0" if "sac_grasp" in gname else "#00b894")
            ax.bar(i, r.ret.mean(), 0.7, color=col)
            if len(r) > 1:
                ax.scatter(np.full(len(r), i), r.ret, s=12, color=TEXT, zorder=3)
            else:
                ax.errorbar(i, r.ret.iloc[0], yerr=1.96 * r.ret_se.iloc[0], color=TEXT, lw=1, capsize=3)
        ax.set_xticks(range(len(order)), [o.replace("PPO-HL", "PPO-HL\n").replace(" (calibrated)", "\n(calibrated)")
                                          for o in order], fontsize=8)
        ax.set_title(f"low-level = {'SAC-Grasp' if lo == 'sac_grasp' else 'Rule + servo'}")
        ax.set_ylabel("HL return (200 eval episodes, 8s budget)")
        _bar_ends(ax)
    fig.suptitle("Experiment 3: which object to pick next", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hl_select.png"))
    plt.close(fig)
    del ep


if __name__ == "__main__":
    fig_verify()
    fig_latency()
    fig_paired()
    fig_probe()
    fig_hl()
    print("figures ->", FIG, sorted(os.listdir(FIG)))
