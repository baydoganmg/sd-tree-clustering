"""Seed-1 re-anchor artifacts: Table-1 fragment + cluster-grid + clean scatter.

Outputs:
- latex/rt_rules_seed1.tex          (same 7-column format as main.tex tab:rt_rules)
- figures/rt_cluster_grid_s1.{png,pdf}      (same design as rt_cluster_grid)
- figures/scatter_medoids_clean_s1.{png,pdf} (same design as scatter_medoids_clean)

Numbers come ONLY from results/teacup_s1/ + results/e1_seed1/ + cache (no hand-typing).
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REV = Path("/media/baydogan/files/Research/SD/TugrulMelis/TreeClustering_Article_Final/experiments")
TEX = REV / "latex"
FIG = REV / "figures"
S1 = REV / "results" / "teacup_s1"
E1 = REV / "results" / "e1_seed1"
TEX.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

TAD, PD = "temperature_adjustment_delay", "perception_delay"
plt.rcParams["font.family"] = "serif"


def bounds_from(txt, var):
    """Interval bounds for var from a rules.json path text (phase2_tables.py recipe)."""
    lo, hi = -np.inf, np.inf
    for m in re.finditer(r"([\d.]+)?\s*[<≤]\s*" + var + r"\s*[<≤]\s*([\d.]+)", txt):
        if m.group(1):
            lo = max(lo, float(m.group(1)))
        hi = min(hi, float(m.group(2)))
    for m in re.finditer(var + r"\s*(≤|<|≥|>)\s*([\d.]+)", txt):
        op, v = m.group(1), float(m.group(2))
        if op in ("≤", "<"):
            hi = min(hi, v)
        else:
            lo = max(lo, v)
    return lo, hi


def fmt_rule(lo, hi):
    """Interval text like main.tex Table 1 (2-decimal thresholds, trailing zeros kept)."""
    lo_f = None if np.isinf(lo) else f"{lo:.2f}"
    hi_f = None if np.isinf(hi) else f"{hi:.2f}"
    if lo_f is not None and hi_f is not None:
        return f"${lo_f} < \\cdot \\leq {hi_f}$"
    if hi_f is not None:
        return f"$\\leq {hi_f}$"
    if lo_f is not None:
        return f"$> {lo_f}$"
    return "--"


def table_rt_rules_seed1():
    S = pd.read_csv(E1 / "cluster_summary.csv").set_index("cluster")
    rules = json.load(open(S1 / "rules.json"))
    rows = []
    for cname in sorted(rules, key=lambda c: int(c[1:])):
        txt = rules[cname]
        tad = bounds_from(txt, TAD)
        pdl = bounds_from(txt, PD)
        s = S.loc[cname]
        rows.append(
            f"{cname:<3} & {fmt_rule(*tad)} & {fmt_rule(*pdl)} & {int(s['n'])} & "
            f"{s['osc_share']:.2f} & {s['med_cross']:.0f} & {s['med_overshoot']:.2f} \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[h]\n\\centering\n\\small\n"
        "\\begin{tabular}{lllrrrr}\n\\hline\n"
        "Cluster & Temp.\\ Adjustment Delay & Perception Delay & $n$ & "
        "Osc.\\ share & Med.\\ crossings & Med.\\ overshoot \\\\\n\\hline\n"
        + body +
        "\n\\hline\n\\end{tabular}\n"
        "\\caption{Parameter rules extracted from the tree for each cluster, with per-cluster "
        "validation against the analytical oscillation condition ($\\mathit{Adjustment\\ Delay} "
        "< 4 \\times \\mathit{Perception\\ Delay}$): cluster size, share of members satisfying "
        "the condition, median number of equilibrium crossings, and median overshoot amplitude "
        "relative to the initial displacement. The dot ($\\cdot$) stands for the parameter "
        "name.}\n"
        "\\label{tab:rt_rules}\n\\end{table}\n")
    (TEX / "rt_rules_seed1.tex").write_text(tex)
    print("[tex] rt_rules_seed1.tex")


def fig_cluster_grid():
    A = pd.read_csv(S1 / "assignments.csv")
    M = pd.read_csv(S1 / "medoids.csv")
    Y = np.load(REV / "cache" / "teacup_s1_std_full.npz")["Y_full"]  # (1000, 2, 101)
    art = Y[:, 0, :]
    t = np.arange(art.shape[1])  # dt = 1, t = 0..100
    medoid_row = dict(zip(M["cluster_name"], M["medoid_sample_id"]))
    order = sorted(A["cluster"].unique(), key=lambda c: int(c[1:]))
    nrow, ncol = 4, 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 10), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for k, cname in enumerate(order):
        ax = axes_flat[k]
        idx = np.flatnonzero((A["cluster"] == cname).values)
        for i in idx:
            ax.plot(t, art[i], color="#4477AA", alpha=0.25, lw=0.7)
        ax.plot(t, art[medoid_row[cname]], color="black", lw=2.2)
        ax.set_title(f"{cname} (n={len(idx)})", fontsize=12)
        ax.grid(True, alpha=0.3, lw=0.5)
        ax.set_xticks([0, 25, 50, 75, 100])
    # drop unused panels; re-enable x tick labels on the lowest live axes per column
    used = len(order)
    for k in range(used, nrow * ncol):
        axes_flat[k].remove()
    for col in range(ncol):
        live = [r for r in range(nrow) if r * ncol + col < used]
        if live:
            axes[max(live), col].tick_params(labelbottom=True)
    fig.supxlabel("Time", fontsize=13)
    fig.supylabel("ART", fontsize=13)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"rt_cluster_grid_s1.{ext}", dpi=160)
    plt.close(fig)
    print("[fig] rt_cluster_grid_s1.{png,pdf}")


def fig_scatter_clean():
    A = pd.read_csv(S1 / "assignments.csv")
    rules = json.load(open(S1 / "rules.json"))
    order = sorted(A["cluster"].unique(), key=lambda c: int(c[1:]))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(9, 7.7))
    for k, cname in enumerate(order):
        sub = A[A["cluster"] == cname]
        ax.scatter(sub[PD], sub[TAD], s=14, color=cmap(k % 20), alpha=0.9, lw=0)
    for cname in order:
        x0, x1 = bounds_from(rules[cname], PD)
        y0, y1 = bounds_from(rules[cname], TAD)
        x0 = max(x0, 1); x1 = min(x1, 21); y0 = max(y0, 1); y1 = min(y1, 21)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor="gray", lw=0.8, alpha=0.9))
        ax.annotate(cname, ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=11,
                    ha="center", va="center", color="black")
    ax.set_xlim(0.3, 21.7)
    ax.set_ylim(0.3, 21.7)
    ax.set_xlabel("Perception Delay", fontsize=13)
    ax.set_ylabel("Temperature Adjustment Delay", fontsize=13)
    ax.grid(True, alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"scatter_medoids_clean_s1.{ext}", dpi=160)
    plt.close(fig)
    print("[fig] scatter_medoids_clean_s1.{png,pdf}")


if __name__ == "__main__":
    table_rt_rules_seed1()
    fig_cluster_grid()
    fig_scatter_clean()
