"""Regenerate figures/prim_trajectories.{pdf,png} from the cached peeling trajectories.

Replaces the original bench_prim_traj.py rendering, whose in-figure text used vocabulary
that differs from the manuscript's. This script only re-renders
experiments/results/bench/prim_trajectories_seed1.csv; it computes nothing.
Titles/legends follow the manuscript's language: "temperature adjustment case",
"harmonic-mean maximum", "native point (density >= 0.8)".
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "experiments/results/bench/prim_trajectories_seed1.csv"
OUT = ROOT / "figures/prim_trajectories"

d = pd.read_csv(CSV)
clusters = sorted(d["cluster"].unique())
cmap = plt.get_cmap("tab20")

fig, ax = plt.subplots(figsize=(8.6, 5.4))
for i, c in enumerate(clusters):
    g = d[d["cluster"] == c].sort_values("step")
    col = cmap(i % 20)
    ax.plot(g["coverage"], g["density"], "-", color=col, lw=1.4, alpha=0.85,
            label=f"cluster of {int(g['cluster_n'].iloc[0])} runs")
    fm = g[g["fmax_selected"]]
    if len(fm):
        ax.plot(fm["coverage"], fm["density"], "o", color=col, ms=8,
                mec="black", mew=0.8, zorder=5)
    na = g[g["native08_selected"]]
    if len(na):
        ax.plot(na["coverage"], na["density"], "s", color=col, ms=8,
                mec="black", mew=0.8, zorder=5)

ax.axhline(0.8, color="0.4", lw=0.9, ls=":")
ax.text(0.005, 0.805, "density 0.8", fontsize=8, color="0.35", va="bottom")
ax.set_xlabel("coverage")
ax.set_ylabel("density")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.set_title("PRIM peeling trajectories per $k$-medoids cluster\n"
             "(temperature adjustment case, typical replication, $k$ = 15)", fontsize=10)

from matplotlib.lines import Line2D
handles = [
    Line2D([], [], marker="o", color="0.25", ls="none", ms=8, mec="black",
           label="harmonic-mean maximum (≥ 30 runs)"),
    Line2D([], [], marker="s", color="0.25", ls="none", ms=8, mec="black",
           label="native point (density ≥ 0.8)"),
]
ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)
fig.tight_layout()
fig.savefig(OUT.with_suffix(".pdf"))
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print("wrote", OUT.with_suffix(".pdf"), "and .png")
