"""PRIM coverage-density peeling TRAJECTORIES for the k-medoids(15)+PRIM
baseline (teacup, seed 1). The panel wants the full trajectories shown, not a single
point convention.

For each of the 15 one-vs-rest cluster targets: run PRIM (peel_alpha=0.05, mass_min=30,
_peel/_paste directly so the ema 'dump box' acceptance gate cannot discard the trajectory)
and export every peeling step (coverage, density, mass, res_dim). Two selection
conventions are marked per curve:
  F-max      argmax F(coverage,density) subject to mass >= 30      (our e2/bench convention)
  native-0.8 the max-coverage point with density >= 0.80           (classic PRIM stopping)
Writes results/bench/prim_trajectories_seed1.csv + prim_trajectories.png/.pdf.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kmedoids as km  # noqa: E402
import sdlib  # noqa: E402

OUT = sdlib.RESULTS / "bench"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 1
K = 15
MIN_MASS = 30
PEEL_ALPHA = 0.05
RNG = 0


def prim_trajectory(X, y_bool, n_min):
    """Full peeling trajectory (dump-box gate bypassed); returns DataFrame of steps."""
    from ema_workbench.analysis import prim as ema_prim
    from ema_workbench.analysis import scenario_discovery_util as sdutil
    p = ema_prim.Prim(X, y_bool.astype(int), threshold=0.999, peel_alpha=PEEL_ALPHA,
                      mass_min=n_min / len(X), mode=sdutil.RuleInductionType.BINARY)
    p._update_yi_remaining(p)
    box = ema_prim.PrimBox(p, p.box_init, p.yi_remaining[:])
    box = p._peel(box)
    box = p._paste(box)
    return box.peeling_trajectory.copy()


def select_points(tr, n_total, n_min):
    """(F-max step id, native-0.8 step id or None)."""
    ok = tr[tr["mass"] * n_total >= n_min]
    if ok.empty:
        ok = tr.iloc[[0]]
    f = 2 * ok["coverage"] * ok["density"] / (ok["coverage"] + ok["density"]).replace(0, np.inf)
    i_fmax = int(f.idxmax())
    dense = tr[tr["density"] >= 0.80]
    i_nat = int(dense["coverage"].idxmax()) if not dense.empty else None
    return i_fmax, i_nat


def main():
    t0 = time.time()
    X = pd.read_csv(sdlib.RESULTS / f"teacup_s{SEED}" / "params.csv").astype(float)
    D = np.load(sdlib.CACHE / f"teacup_s{SEED}_std_dtw.npz")["dsum"].astype(np.float64)
    labels = km.fasterpam(D, K, random_state=RNG).labels.astype(int)

    all_rows = []
    for c in range(K):
        y = labels == c
        if y.sum() < MIN_MASS:
            print(f"[bench3] cluster {c}: n={y.sum()} < {MIN_MASS}, skipped", flush=True)
            continue
        tr = prim_trajectory(X, y, MIN_MASS)
        i_fmax, i_nat = select_points(tr, len(X), MIN_MASS)
        tr = tr.reset_index().rename(columns={"index": "step"})
        tr["cluster"] = c
        tr["cluster_n"] = int(y.sum())
        tr["fmax_selected"] = tr["step"] == i_fmax
        tr["native08_selected"] = (tr["step"] == i_nat) if i_nat is not None else False
        all_rows.append(tr[["cluster", "cluster_n", "step", "coverage", "density",
                            "mass", "res_dim", "fmax_selected", "native08_selected"]])
        nat = "none" if i_nat is None else f"step {i_nat}"
        print(f"[bench3] cluster {c} (n={y.sum()}): {len(tr)} steps, "
              f"F-max step {i_fmax} (cov={tr.loc[i_fmax,'coverage']:.2f}, "
              f"dens={tr.loc[i_fmax,'density']:.2f}), native-0.8 {nat}", flush=True)
    long = pd.concat(all_rows, ignore_index=True)
    long.to_csv(OUT / "prim_trajectories_seed1.csv", index=False)

    # ---- figure -------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    C_LINE, C_FMAX, C_NAT = "#8b98a8", "#4477AA", "#EE6677"  # gray-blue, blue, red (CVD-safe)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for c, g in long.groupby("cluster"):
        ax.plot(g["coverage"], g["density"], "-", color=C_LINE, lw=1.1, alpha=0.75,
                zorder=1, solid_capstyle="round")
    fm = long[long["fmax_selected"]]
    na = long[long["native08_selected"]]
    ax.scatter(fm["coverage"], fm["density"], s=42, facecolor=C_FMAX, edgecolor="white",
               linewidth=1.0, zorder=3, label=r"F-max selection (mass $\geq$ 30)")
    ax.scatter(na["coverage"], na["density"], s=48, marker="s", facecolor="none",
               edgecolor=C_NAT, linewidth=1.4, zorder=4,
               label=r"native selection (density $\geq$ 0.8)")
    ax.axhline(0.8, color=C_NAT, lw=0.7, ls=(0, (4, 3)), alpha=0.45, zorder=0)
    ax.set_xlabel("coverage")
    ax.set_ylabel("density")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, lw=0.4, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=9, handletextpad=0.4)
    ax.set_title(f"PRIM peeling trajectories per k-medoids cluster\n"
                 f"(teacup, seed {SEED}, k = {K})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "prim_trajectories.png", dpi=300)
    fig.savefig(OUT / "prim_trajectories.pdf")
    n08 = int(long.groupby("cluster")["native08_selected"].any().sum())
    print(f"[bench3] DONE in {time.time()-t0:.0f}s -> prim_trajectories_seed1.csv + "
          f"figure; {n08}/{long['cluster'].nunique()} clusters ever reach density 0.8",
          flush=True)


if __name__ == "__main__":
    main()
