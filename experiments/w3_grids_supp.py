"""Supplementary World3 cluster grids for IO, IOPC, PPOL.

Same layout and conventions as figures/w3_cluster_grid.pdf (POP, main text Figure 5):
4x4 grid, all fifteen clusters ordered C1..C15, thin member curves, bold black medoid,
shared y-axis per figure, x = 1900..2100.

Inputs (all cached; no simulation):
  cache/world3_s0_tied_sim.npz          Y_dtw (1000, 4, 201) raw outputs POP, IO, IOPC, PPOL
  results/world3_s0_merged/assignments.csv   run -> cluster
  results/world3_s0_merged/medoids.csv       cluster -> medoid_sample_id

Outputs: ../figures/w3_cluster_grid_{io,iopc,ppol}.{pdf,png}
Run:  python3 w3_grids_supp.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REV = Path(__file__).resolve().parent
FIG = REV.parent / "figures"

Y = np.load(REV / "cache/world3_s0_tied_sim.npz", allow_pickle=True)["Y_dtw"]
A = pd.read_csv(REV / "results/world3_s0_merged/assignments.csv")
MED = pd.read_csv(REV / "results/world3_s0_merged/medoids.csv").set_index("cluster_name")
lab = A["cluster"].values
years = np.linspace(1900, 2100, Y.shape[2])
clusters = [f"C{i}" for i in range(1, 16)]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
})

VARS = [
    (1, "io", "IO (trillions)", 1e12),
    (2, "iopc", "IOPC", 1.0),
    (3, "ppol", "PPOL (billions)", 1e9),
]

for vidx, tag, ylabel, scale in VARS:
    V = Y[:, vidx, :] / scale
    ymax = np.percentile(V, 99.5) * 1.05
    fig, axes = plt.subplots(4, 4, figsize=(11.5, 9.5), sharex=False, sharey=True)
    for k, c in enumerate(clusters):
        ax = axes.flat[k]
        m = lab == c
        for row in V[m]:
            ax.plot(years, row, color="steelblue", alpha=0.25, lw=0.5)
        med_id = int(MED.loc[c, "medoid_sample_id"])
        ax.plot(years, V[med_id], color="black", lw=1.8)
        ax.set_title(f"{c} (n={int(m.sum())})")
        ax.set_xlim(1900, 2100)
        ax.set_ylim(0, ymax)
        ax.set_xticks([1900, 1950, 2000, 2050, 2100])
        if k // 4 < 3 and k + 4 < 15:
            ax.set_xticklabels([])
    axes.flat[15].axis("off")
    fig.supxlabel("Year")
    fig.supylabel(ylabel)
    fig.tight_layout(rect=(0.015, 0.015, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"w3_cluster_grid_{tag}.{ext}", dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"[w3grids] wrote w3_cluster_grid_{tag}.pdf/.png  (ymax {ymax:.3g})")
