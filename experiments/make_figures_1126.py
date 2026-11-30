"""
실험 결과 그림 (experiments/figures/*.png). 결과 CSV 만 읽는다 (시뮬레이션 없음).
    python experiments/make_figures_1126.py
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
E1, E2, E3, E4 = (os.path.join(HERE, d, "results") for d in
                  ("exp1_state_ablation_1126", "exp2_accel_limit_1126", "exp3_shock_generalization_1126",
                   "exp4_force_speed_joint_1126"))

# 정책(엔티티)별 고정 색: 순서 고정, 기준선은 회색
C = {"SAC-Full": "#257de0", "SAC-Phase": "#f47230", "Mimic": "#00b894", "Schedule": "#f2a600", "other": "#9c9c9c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def color_of(name: str) -> str:
    n = name.replace("(4N fixed task) ", "").replace("(zero-shot) ", "")
    if n.startswith("Mimic"):
        return C["Mimic"]
    if n.startswith("SAC-Joint-Phase") or n.startswith("SAC-Phase"):
        return C["SAC-Phase"]
    if n.startswith("SAC-Joint") or n.startswith("SAC-Full"):
        return C["SAC-Full"]
    if n.startswith("Schedule") or n.startswith("Rule: schedule") or n.startswith("Rule: F="):
        return C["Schedule"]
    return C["other"]


def hbar(ax, names, vals, errs=None, fmt="{:.1f}"):
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, xerr=errs, color=[color_of(n) for n in names], height=0.62,
            error_kw=dict(ecolor=TEXT2, lw=1, capsize=3), edgecolor="white", linewidth=2)
    ax.set_yticks(y, names)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color=TEXT2, lw=0.8)
    lo = min(0, min(vals))
    for yi, v, e in zip(y, vals, errs if errs is not None else [0] * len(vals)):
        e = 0 if (e is None or np.isnan(e)) else e
        ax.text(v + e + (abs(lo) + max(vals)) * 0.01 if v >= 0 else v - e - 1, yi, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", color=TEXT, fontsize=9)


def fig_exp1():
    g = pd.read_csv(os.path.join(E1, "eval_group_summary.csv"))
    rename = {"Mimic smooth": "Mimic(SAC-Full) + smooth", "Mimic raw": "Mimic(SAC-Full) raw"}
    g["group"] = g["group"].replace(rename)
    g = g[~g.group.str.startswith("(ref)")].sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    hbar(ax, list(g.group), list(g["mean"]), list(g["std"]))
    ax.set_xlabel("Return (100 eval episodes; SAC/Mimic = mean ± std over 3 training seeds)")
    ax.set_title("Exp1. SAC-Full vs SAC-Phase (shock + grasp offset task)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp1_full_vs_phase.png"))

    m = pd.read_csv(os.path.join(E1, "masked_paired.csv"))
    s = m.groupby("group")["diff"].agg(["mean", "std"]).reindex(["all", "velocity", "position+slip"])
    gap = pd.read_csv(os.path.join(E1, "paired_diffs.csv"))
    gap = gap[gap.b.str.startswith("SAC-Phase")]["diff"]
    names = ["Freeze all object state", "Freeze object velocity", "Freeze rel. position + slip",
             "(ref) SAC-Phase - SAC-Full"]
    vals = list(s["mean"]) + [-gap.mean()]
    errs = list(s["std"]) + [gap.std()]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, xerr=errs, color=[C["SAC-Full"]] * 3 + [C["SAC-Phase"]], height=0.6,
            error_kw=dict(ecolor=TEXT2, lw=1, capsize=3))
    ax.set_yticks(y, names)
    for yi, v in zip(y, vals):
        ax.text(-0.4, yi, f"{v:.1f}", va="center", ha="right", color="white", fontsize=9, fontweight="bold")
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(min(vals) - max(errs) - 6, 2)
    ax.set_xlabel("Return change vs. intact SAC-Full (paired; mean ± std over 3 seeds)")
    ax.set_title("Exp1. Intervention: freeze SAC-Full's object inputs after grasp", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp1_intervention.png"))


def fig_exp3():
    g = pd.read_csv(os.path.join(E3, "summary_by_group.csv"))
    levels = ["none", "train 10-25", "hard 25-35", "extreme 35-45"]
    show = {"SAC-Full": "SAC-Full", "SAC-Phase": "SAC-Phase", "Mimic(SAC-Full) smooth": "Mimic + smooth",
            "Schedule rule (tuned)": "Schedule rule", "Fixed v=0.2": "Fixed v=0.2"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, pr, title in zip(axes, ("A_time", "B_progress"),
                             ("A: original (time-based shocks)", "B: controlled exposure (1 shock / carry)")):
        ends = []
        for grp, lab in show.items():
            sub = g[(g.group == grp) & g.protocol.isin([pr, "none"])].set_index("level").reindex(levels)
            col = color_of(grp)
            ax.plot(range(4), sub.ret, color=col, lw=2, marker="o", ms=6, markeredgecolor="white", mew=2, label=lab)
            ends.append([sub.ret.iloc[-1], lab])
        ends.sort(key=lambda e: -e[0])          # 끝 라벨이 겹치지 않게 최소 간격 9 로 벌림
        for k in range(1, len(ends)):
            ends[k][0] = min(ends[k][0], ends[k - 1][0] - 9)
        for yv, lab in ends:
            ax.text(3.1, yv, lab, color=TEXT, va="center", fontsize=8.5)
        ax.set_xticks(range(4), ["none", "10-25\n(train)", "25-35", "35-45"])
        ax.set_xlim(-0.2, 4.3)
        ax.set_xlabel("Shock magnitude [m/s²]")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_ylabel("Return (100 episodes; SAC = mean of 3 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Exp3. Generalization to unseen shock strengths", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "exp3_shock_levels.png"))

    d = pd.read_csv(os.path.join(E3, "decompose_return.csv"), index_col=0)
    conds = list(d.columns)
    ents = ["SAC-Full", "SAC-Phase", "Schedule rule (tuned)"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.26
    for k, e in enumerate(ents):
        xs = np.arange(len(conds)) + (k - 1) * w
        ax.bar(xs, d.loc[e, conds], width=w - 0.02, color=color_of(e), label=e.replace(" (tuned)", ""),
               edgecolor="white", linewidth=2)
    for i, c in enumerate(conds):
        diff = d.loc["SAC-Full", c] - d.loc["Schedule rule (tuned)", c]
        ax.text(i, d.loc[ents, c].max() + 3, f"Full − rule\n+{diff:.1f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(conds)), [c.replace(" / ", "\n") for c in conds])
    ax.set_ylim(0, d.loc[ents].values.max() + 22)
    ax.set_ylabel("Return")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    ax.set_title("Exp3. Where does SAC-Full's advantage come from? (shock × grasp offset)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp3_decomposition.png"))


def seed_group(df, prefix_map):
    rows = []
    for lab, r in df.iterrows():
        rows.append((lab, r))
    return rows


def fig_simple(path_csv, title, out, drop_prefix=None, col="return", xlabel="Return (100 eval episodes)"):
    s = pd.read_csv(path_csv, index_col=0)
    s = s[~s.index.str.startswith("Oracle")] if drop_prefix else s
    # 같은 그룹의 시드는 평균 ± std
    grp = s.index.str.replace(r" s\d$", "", regex=True)
    t = s.groupby(grp)[col].agg(["mean", "std"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.3))
    hbar(ax, list(t.index), list(t["mean"]), list(t["std"]))
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, out))


def main():
    fig_exp1()
    fig_exp3()
    if os.path.exists(os.path.join(E4, "eval_summary.csv")):
        fig_simple(os.path.join(E4, "eval_summary.csv"), "Exp4. Force + speed control: return (incl. force penalty)",
                   "exp4_joint_return.png", drop_prefix=True)
        fig_simple(os.path.join(E4, "eval_summary.csv"), "Exp4. Task score (excl. force penalty)",
                   "exp4_joint_task_score.png", drop_prefix=True, col="task_score",
                   xlabel="20·success + 2·lift − 10·drop − time (100 eval episodes)")
    if os.path.exists(os.path.join(E2, "eval_summary.csv")):
        fig_simple(os.path.join(E2, "eval_summary.csv"), "Exp2. Acceleration limit a_max = 12 m/s² (all policies)",
                   "exp2_accel_limit.png")
    print("saved ->", FIG, sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
