"""
불완전 관측 실험 그림 (figures/*.png). results/*.csv 만 읽는다 (시뮬레이션 없음).
    python experiments/partial_obs_1126/make_figures.py
"""

from __future__ import annotations

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("PO_RESULTS", os.path.join(HERE, "results"))
FIG = os.environ.get("PO_FIGURES", os.path.join(HERE, "figures"))
os.makedirs(FIG, exist_ok=True)

# 정책(엔티티)별 고정 색 (기본 범주 팔레트 1~6번 순서), 참고/기타는 회색
C = {"SAC-History": "#257de0", "SAC-Partial": "#f47230", "SAC-Full": "#00b894", "Rule": "#f2a600",
     "speed-only": "#ee7fac", "SAC-Grasp": "#008a17", "other": "#9c9c9c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def color_of(n: str) -> str:
    if n.startswith("(ref)"):
        return C["other"]
    if "speed-only" in n:
        return C["speed-only"]
    if "frozen" in n or "noisy sensor" in n:
        return C["other"]
    for k in ("SAC-Grasp", "SAC-History", "SAC-Partial", "SAC-Full"):
        if n.startswith(k):
            return C[k]
    if n.startswith("Rule"):
        return C["Rule"]
    return C["other"]


def hbar(ax, names, vals, errs=None, fmt="{:.1f}"):
    y = np.arange(len(names))[::-1]
    errs = [0 if (e is None or np.isnan(e)) else e for e in (errs if errs is not None else [0] * len(vals))]
    ax.barh(y, vals, xerr=errs, color=[color_of(n) for n in names], height=0.62,
            error_kw=dict(ecolor=TEXT2, lw=1, capsize=3), edgecolor="white", linewidth=2)
    ax.set_yticks(y, names)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color=TEXT2, lw=0.8)
    span = max(max(vals), 0) - min(min(vals), 0)
    for yi, v, e in zip(y, vals, errs):
        ax.text(v + e + span * 0.015 if v >= 0 else v - e - span * 0.015, yi, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", color=TEXT, fontsize=9)


def fig_main():
    p = os.path.join(RES, "main_summary.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p, index_col=0).sort_values("return", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    names = list(t.index)
    hbar(axes[0], names, list(t["return"]), list(t["return_std"]))
    axes[0].set_xlabel("Return (200 eval episodes; SAC = mean ± std over 3 seeds)")
    axes[0].set_title("Return (incl. force & time cost)", loc="left")
    hbar(axes[1], names, list(t["drops"]), fmt="{:.2f}")
    axes[1].set_yticks([])
    axes[1].set_xlabel("Drops per episode")
    axes[1].set_title("Drops", loc="left")
    hbar(axes[2], names, list(t["force_cost"]))
    axes[2].set_yticks([])
    axes[2].set_xlabel("Force cost per episode (task score − return)")
    axes[2].set_title("Force cost", loc="left")
    fig.suptitle("Partial observability (noise 5mm, delay 50ms) + force·speed control, a_max = 12 m/s²",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "po_main.png"))
    plt.close(fig)


def fig_paired():
    p = os.path.join(RES, "main_paired.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d["cmp"] = d.a.str.replace(r" s\d+$", "", regex=True) + "  −  " + d.b.str.replace(r" s\d+$", "", regex=True)
    d["seed"] = d.a.str.extract(r" s(\d+)$")[0]
    order = list(dict.fromkeys(d.cmp))
    fig, ax = plt.subplots(figsize=(10.5, 0.5 * len(order) + 1.2))
    for i, c in enumerate(order):
        sub = d[d.cmp == c].reset_index(drop=True)
        y = len(order) - 1 - i
        col = color_of(c)
        for j, r in sub.iterrows():
            yy = y + (j - 1) * 0.18
            ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=2, solid_capstyle="round")
            ax.plot(r["diff"], yy, "o", ms=8, color=col, mec="white", mew=2)
    ax.set_yticks(range(len(order))[::-1], order)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Paired return diff. on same eval seeds (dot = mean, line = 95% CI, 1 row per training seed)")
    ax.set_title("Paired comparisons (RQ1–RQ3)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "po_paired.png"))
    plt.close(fig)


ROBUST_ORDER = ["SAC-Full (oracle)", "SAC-History", "SAC-Partial", "SAC-History speed-only", "SAC-Grasp",
                "Rule (F=6 + schedule)", "Rule + reactive", "Rule + servo"]


def fig_robust():
    p = os.path.join(RES, "robust_summary.csv")
    if not os.path.exists(p):
        return
    g = pd.read_csv(p)
    panels = [("A", "noise", "Sensor noise σ [mm] (delay 50ms)", r"noise=([\d.]+)mm"),
              ("B", "delay", "Observation delay [ms] (noise 5mm)", r"delay=([\d.]+)ms"),
              ("C", "shock", "External shock [m/s²] (sensor = training)", r"shock=(.+)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    styles = {"Rule + reactive": "--", "Rule + servo": ":"}
    for ax, (pre, _, xl, rx) in zip(axes, panels):
        sub = g[g.cond.str.startswith(pre)].copy()
        sub["x"] = sub.cond.str.extract(rx)[0]
        if pre == "C":
            cats = ["none", "10-25", "25-35", "35-45"]
            sub["xv"] = sub.x.map({c: i for i, c in enumerate(cats)})
            ax.set_xticks(range(len(cats)), cats)
        else:
            sub["xv"] = sub.x.astype(float)
        for grp in [x for x in ROBUST_ORDER if x in set(sub.group)]:
            s = sub[sub.group == grp].sort_values("xv")
            ax.plot(s.xv, s.ret, styles.get(grp, "-"), color=color_of(grp), lw=2, marker="o", ms=8, mec="white",
                    mew=2, label=grp)
        if pre != "C":
            ax.axvline(5 if pre == "A" else 50, color=GRID, lw=6, zorder=0)
            ax.text(5 if pre == "A" else 50, ax.get_ylim()[0], " train", color=TEXT2, fontsize=8, va="bottom")
        ax.set_xlabel(xl)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Return (100 eval episodes; SAC = mean of 3 seeds)")
    axes[0].set_title("Step 5. Robustness (no retraining)", loc="left")
    h, lab = axes[2].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "po_robust.png"))
    plt.close(fig)


def fig_probe():
    """운반 중 실제 공-집게 상대 속도 (축별 |v|) 의 CCDF 와 센서 차분 잡음 바닥."""
    p = os.path.join(RES, "cache_probe.traj.jsonl")
    if not os.path.exists(p):
        return
    tr = pd.read_json(p, lines=True)
    c = tr[tr.phase.isin(["LIFT", "TRANSPORT", "LOWER"])].dropna(subset=["rv_x"])
    v = np.sort(np.abs(c[["rv_x", "rv_y", "rv_z"]].values).ravel())
    ccdf = 1.0 - np.arange(len(v)) / len(v)
    floor = np.sqrt(2) * 0.005 / 0.1
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    m = v > 1e-5
    ax.loglog(v[m], ccdf[m], color=C["SAC-History"], lw=2)
    ax.axvline(floor, color=TEXT2, lw=1, ls="--")
    frac = float(np.mean(v > floor))
    ax.text(floor * 1.1, 0.3, f"finite-diff noise floor\n√2·σ/0.1s = {floor * 100:.1f} cm/s\n→ only {frac * 100:.1f}% of samples above",
            color=TEXT, fontsize=9, va="top")
    ax.grid(color=GRID, lw=0.8, which="major")
    ax.set_axisbelow(True)
    ax.set_xlabel("|true ball − claw relative velocity| per axis during carry [m/s]")
    ax.set_ylabel("Fraction of samples ≥ x")
    ax.set_title("Ball velocity is mostly below the camera noise floor", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "po_probe.png"))
    plt.close(fig)


CLEAN_ORDER = ["SAC-Full (oracle)", "SAC-History-clean", "SAC-Partial-clean", "SAC-History", "SAC-Partial",
               "SAC-History-clean -> noisy sensor", "SAC-Partial-clean -> noisy sensor"]


def fig_clean():
    p = os.path.join(RES, "clean_summary.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p, index_col=0)
    t = t.loc[[x for x in CLEAN_ORDER if x in t.index]]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    hbar(ax, list(t.index), list(t["return"]), list(t["return_std"]))
    ax.set_xlabel("Return (200 eval episodes; mean ± std over 3 seeds)")
    ax.set_title("Oracle gap: missing information vs sensor noise/delay", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "po_clean.png"))
    plt.close(fig)


def fig_grasp():
    p = os.path.join(RES, "grasp_summary.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p, index_col=0).sort_values("return", ascending=False)
    names = list(t.index)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    hbar(axes[0], names, list(t["return"]), list(t["return_std"]))
    axes[0].set_xlabel("Return (200 eval episodes)")
    axes[0].set_title("Return", loc="left")
    hbar(axes[1], names, list(t["grasp_err_mm"]))
    axes[1].set_yticks([])
    axes[1].set_xlabel("Claw–ball offset at grasp [mm] (machine error ≈ 15mm)")
    axes[1].set_title("Grasp error", loc="left")
    hbar(axes[2], names, list(t["drops"]), fmt="{:.2f}")
    axes[2].set_yticks([])
    axes[2].set_xlabel("Drops per episode")
    axes[2].set_title("Drops", loc="left")
    fig.suptitle("Priority 3. Agent also chooses where to grasp (Δx, Δy during descent)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "po_grasp.png"))
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_main, fig_paired, fig_robust, fig_probe, fig_grasp, fig_clean):
        f()
        print("ok", f.__name__)
