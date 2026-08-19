"""E1 for the typical seed (re-anchor package) — parameterized copy of e1_ground_truth.py.

Analytical rule (Yücel & Barlas 2011): oscillatory ⇔ tad < 4 * pd.
Adds the per-cluster validation summary (n, osc share, median crossings, median relative
overshoot) that for seed 0 lived in results/e1/cluster_summary.csv (recipe identical to
phase4_reconcile.py's re-derivation: crossings = sign changes of ART, overshoot =
max(ART,0)/5 with ART(0) = -5 and equilibrium exactly 0).

Outputs -> results/e1_seed{SEED}/ + figures/e1_scatter_diagonal_s{SEED}.{png,pdf}.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import sdlib

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1

REV = sdlib.REV
OUT = sdlib.RESULTS / f"e1_seed{SEED}"
FIG = REV / "figures"
OUT.mkdir(exist_ok=True, parents=True)
FIG.mkdir(exist_ok=True, parents=True)

TAD, PD = "temperature_adjustment_delay", "perception_delay"


def bounds_from(txt, var):
    """Interval bounds for var from a rules path text (phase2_tables.py recipe).

    NOTE: sdlib.stage2.parse_constraints_from_path_text drops the LOWER bound of
    chained inequalities ("a < var <= b" -> only "<= b"); the seed-0
    e1_scatter_diagonal figure was drawn with that parser, so some of its rectangles
    lack lower edges. This regex handles the chained form correctly.
    """
    import re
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


def analytical_label(tad, pd_):
    return (np.asarray(tad) < 4.0 * np.asarray(pd_)).astype(int)  # 1 = oscillatory


def perp_margin(tad, pd_):
    """Signed perpendicular distance to the line tad = 4*pd (positive = oscillatory side)."""
    return (4.0 * np.asarray(pd_) - np.asarray(tad)) / np.sqrt(17.0)


def leaf_majority_map(leaf_ids, y):
    m = {}
    for lid in np.unique(leaf_ids):
        m[int(lid)] = int(np.round(y[leaf_ids == lid].mean()))
    return m


def scores(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    rec1 = tp / max(tp + fn, 1)
    rec0 = tn / max(tn + fp, 1)
    return dict(
        accuracy=float((tp + tn) / cm.sum()),
        kappa=float(cohen_kappa_score(y_true, y_pred)),
        balanced_accuracy=float((rec0 + rec1) / 2),
        recall_osc=float(rec1), recall_gs=float(rec0),
        precision_osc=float(tp / max(tp + fp, 1)), precision_gs=float(tn / max(tn + fn, 1)),
        confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
    )


def main():
    res = sdlib.run_case("teacup", seed=SEED)  # fully cached (sim + DTW); tree refit is fast
    A = pd.read_csv(sdlib.RESULTS / res["tag"] / "assignments.csv")
    y = analytical_label(A[TAD], A[PD])
    A["analytical"] = y
    A["margin"] = perp_margin(A[TAD], A[PD])

    # --- mapping: leaf-majority analytical label
    lm = leaf_majority_map(A["leaf_id"].values, y)
    A["pred_leafmaj"] = A["leaf_id"].map(lm)
    m1 = scores(y, A["pred_leafmaj"].values)

    # --- margin analysis of misclassifications (leaf-majority mapping)
    mis = A[A["pred_leafmaj"] != A["analytical"]]
    bands = [0, 0.5, 1, 2, 4, np.inf]
    rows = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        sel = (A["margin"].abs() >= lo) & (A["margin"].abs() < hi)
        n = int(sel.sum())
        nm = int((A.loc[sel, "pred_leafmaj"] != A.loc[sel, "analytical"]).sum())
        rows.append(dict(band=f"[{lo},{hi})", n=n, misclassified=nm,
                         rate=round(nm / max(n, 1), 4)))
    band_df = pd.DataFrame(rows)

    # --- per-cluster validation summary from cached trajectories (phase4 recipe)
    P = pd.read_csv(sdlib.RESULTS / res["tag"] / "params.csv")
    assert np.allclose(A[TAD], P[TAD]), "row order mismatch assignments vs params"
    Y = np.load(sdlib.CACHE / f"teacup_s{SEED}_std_full.npz")["Y_full"]  # (1000, 2, 101)
    art_traj = Y[:, 0, :]                       # axis 0 = ART; equilibrium exactly 0
    assert np.allclose(art_traj[:, 0], -5.0), "ART(0) != -5 — initial displacement changed?"
    sgn = np.sign(art_traj)
    sgn[sgn == 0] = 1
    ncross = (np.diff(sgn, axis=1) != 0).sum(axis=1)
    ov_amp = np.maximum(art_traj.max(axis=1), 0) / 5.0  # rel. overshoot vs |ART(0)| = 5
    A["crossings"] = ncross
    A["rel_overshoot"] = ov_amp
    cs = (A.assign(y=y).groupby("cluster")
            .agg(n=("y", "size"), osc_share=("y", "mean"),
                 med_cross=("crossings", "median"), med_overshoot=("rel_overshoot", "median"))
            .reset_index())
    cs["_k"] = cs["cluster"].str.extract(r"C(\d+)")[0].astype(int)
    cs = cs.sort_values("_k").drop(columns="_k").round(
        dict(osc_share=3, med_overshoot=3))
    cs.to_csv(OUT / "cluster_summary.csv", index=False)

    # overall crossing shares by analytical label (the "overshoot boundary" sentence)
    crossing_stats = dict(
        pct_osc_crossing=float(100 * (ncross[y == 1] >= 1).mean()),
        pct_gs_crossing=float(100 * (ncross[y == 0] >= 1).mean()),
        mean_cross_osc=float(ncross[y == 1].mean()),
        mean_cross_gs=float(ncross[y == 0].mean()),
    )

    # --- independent audit: art.csv/class.csv (different sample, SMTS-era labels)
    art = pd.read_csv(Path("/media/baydogan/files/Research/SD/TugrulMelis/art.csv"))
    cls = pd.read_csv(Path("/media/baydogan/files/Research/SD/TugrulMelis/class.csv"))
    lab_col = [c for c in cls.columns if cls[c].astype(str).str.contains("osc").any()][0]
    emp = (cls[lab_col].astype(str) == "oscdc").astype(int).values
    y_art = analytical_label(art["tad"], art["pd"])
    audit_emp_vs_ana = scores(y_art, emp)
    # apply OUR tree (trained on the seed-SEED LHS ensemble) to this held-out sample
    Xart = pd.DataFrame({TAD: art["tad"].values, PD: art["pd"].values})
    leaves_art = np.asarray(res["tree"].apply(Xart, res["meta"]["max_depth"])).astype(int)
    pred_art = pd.Series(leaves_art).map(lm).values
    audit_tree_vs_ana = scores(y_art, pred_art)
    audit_tree_vs_emp = scores(emp, pred_art)

    # --- persist
    metrics = dict(
        seed=SEED, n_leaves=res["meta"]["n_leaves"],
        mapping_leaf_majority=m1,
        leaf_majority_table={str(k): v for k, v in lm.items()},
        cluster_gs_majority=[c for c in cs["cluster"]
                             if lm[{v: k for k, v in res["names"].items()}[c]] == 0],
        n_misclassified_train=int(len(mis)),
        share_box_oscillatory=float(y.mean()),
        crossing_stats=crossing_stats,
        heldout_empirical_vs_analytical=audit_emp_vs_ana,
        heldout_tree_vs_analytical=audit_tree_vs_ana,
        heldout_tree_vs_empirical=audit_tree_vs_emp,
        n_train=len(A), n_heldout=len(art),
    )
    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    band_df.to_csv(OUT / "margin_bands.csv", index=False)
    A.to_csv(OUT / "labeled_assignments.csv", index=False)

    # --- figure: scatter + diagonal + leaf boxes + misclassified marks (same design as e1)
    fig, ax = plt.subplots(figsize=(8, 8))
    pal = {0: "#4477AA", 1: "#EE6677"}
    for lab, name in [(0, "goal-seeking (analytical)"), (1, "oscillatory (analytical)")]:
        sub = A[A["analytical"] == lab]
        ax.scatter(sub[PD], sub[TAD], s=14, c=pal[lab], alpha=0.55, label=name, lw=0)
    ax.scatter(mis[PD], mis[TAD], s=60, facecolors="none", edgecolors="black",
               lw=1.2, label=f"misclassified by tree (n={len(mis)})")
    pdx = np.linspace(0, 21, 100)
    ax.plot(pdx, 4 * pdx, "k--", lw=1.5, label="TAD = 4·PD (analytical boundary)")
    # leaf rectangles from rule constraints, labeled with size-rank cluster names
    for lid, txt in res["rules"].items():
        cname = res["names"][int(lid)]
        x0, x1 = bounds_from(txt, PD)
        y0, y1 = bounds_from(txt, TAD)
        x0 = max(x0, 1); x1 = min(x1, 21); y0 = max(y0, 1); y1 = min(y1, 21)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor="gray", lw=0.8, alpha=0.8))
        ax.annotate(cname, ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=7, ha="center",
                    color="dimgray")
    ax.set_xlim(0.5, 21.5); ax.set_ylim(0.5, 21.5)
    ax.set_xlabel("Perception Delay"); ax.set_ylabel("Temperature Adjustment Delay")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"e1_scatter_diagonal_s{SEED}.{ext}", dpi=200)
    plt.close(fig)

    print(json.dumps({k: v for k, v in metrics.items()
                      if k.startswith(("mapping", "heldout", "crossing", "n_mis", "share"))},
                     indent=1))
    print(band_df.to_string(index=False))
    print(cs.to_string(index=False))
    print(f"[saved] {OUT}/metrics.json, margin_bands.csv, cluster_summary.csv, "
          f"labeled_assignments.csv, {FIG}/e1_scatter_diagonal_s{SEED}.*")


if __name__ == "__main__":
    main()
