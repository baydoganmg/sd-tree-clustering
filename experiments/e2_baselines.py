"""E2 — Baselines on the SAME cached DTW matrix.

Methods compared (one tuning convention everywhere; min-mass floor = 30 runs):
  ours          single-pass DTW tree (leaves = clusters = rules; disjoint+exhaustive)
  kmed+PRIM     DTW k-medoids (FasterPAM) -> one-vs-rest PRIM per cluster  [steinmann2020 recipe]
  hier+PRIM     average-linkage hierarchical on DTW -> one-vs-rest PRIM
  kmed+CART     DTW k-medoids -> CART on frozen labels (min_leaf=30)       [kwakkel2016 trio]
Coverage/density per cluster one-vs-rest, macro-averaged (terhorst2026 union-of-leaves recipe
for tree methods). Ground-truth column (teacup only): binary osc prediction via region-majority
vs the analytical alpha<4pd rule (kappa).
Ablations: Euclidean / CID / per-variable-normalized DTW -> ARI vs reference partition.

Usage: python e2_baselines.py <case>          (case: teacup | world3)
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, silhouette_score
from sklearn.tree import DecisionTreeClassifier

import kmedoids as km
import sdlib

CASE = sys.argv[1] if len(sys.argv) > 1 else "teacup"
OUT = sdlib.RESULTS / f"e2_{CASE}"
OUT.mkdir(parents=True, exist_ok=True)
MIN_MASS = 30  # runs; = tree min_samples_leaf (kwakkel2016 fairness convention)
PEEL_ALPHA = 0.05
RNG = 0


# --------------------------------------------------------------------------------
def fscore(c, d):
    return 0.0 if (c + d) == 0 else 2 * c * d / (c + d)


def prim_box_for(X, y_bool, n_min):
    """PRIM one-vs-rest with mechanical box selection: max F(coverage,density) subject to
    mass >= n_min. Returns dict(coverage, density, res_dims, members_mask)."""
    from ema_workbench.analysis import prim as ema_prim
    from ema_workbench.analysis import scenario_discovery_util as sdutil
    p = ema_prim.Prim(X, y_bool.astype(int), threshold=0.999, peel_alpha=PEEL_ALPHA,
                      mass_min=n_min / len(X), mode=sdutil.RuleInductionType.BINARY)
    box = p.find_box()
    tr = box.peeling_trajectory
    ok = tr[tr["mass"] * len(X) >= n_min]
    if ok.empty:
        ok = tr.iloc[[0]]
    i = int((2 * ok["coverage"] * ok["density"] /
             (ok["coverage"] + ok["density"]).replace(0, np.inf)).idxmax())
    box.select(i)
    row = tr.loc[i]
    lims = box.box_lims[i] if isinstance(box.box_lims, list) else box.box_lims
    # membership: runs inside the selected box limits
    inside = np.ones(len(X), dtype=bool)
    res_dims = 0
    for col in X.columns:
        lo, hi = lims[col].iloc[0], lims[col].iloc[1]
        full_lo, full_hi = X[col].min(), X[col].max()
        if lo > full_lo or hi < full_hi:
            res_dims += 1
        inside &= (X[col] >= lo) & (X[col] <= hi)
    return dict(coverage=float(row["coverage"]), density=float(row["density"]),
                res_dims=int(res_dims), inside=inside)


def evaluate_two_stage(X, labels, name, gt=None):
    """One-vs-rest PRIM per cluster label; macro metrics + overlap + composition."""
    labs = np.unique(labels)
    rows, masks = [], {}
    for c in labs:
        y = (labels == c)
        if y.sum() < MIN_MASS:  # too small to box under the fairness floor
            rows.append(dict(cluster=int(c), n=int(y.sum()), coverage=np.nan,
                             density=np.nan, res_dims=np.nan))
            continue
        r = prim_box_for(X, y, MIN_MASS)
        masks[int(c)] = r["inside"]
        rows.append(dict(cluster=int(c), n=int(y.sum()), coverage=r["coverage"],
                         density=r["density"], res_dims=r["res_dims"]))
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / f"composition_{name}.csv", index=False)
    overlaps = sum(int((masks[a] & masks[b]).sum() > 0)
                   for a, b in combinations(masks, 2))
    unexplained = int((~np.logical_or.reduce(list(masks.values()))).sum()) if masks else len(X)
    out = dict(method=name, k=len(labs),
               macro_coverage=float(comp["coverage"].mean()),
               macro_density=float(comp["density"].mean()),
               mean_res_dims=float(comp["res_dims"].mean()),
               n_regions=len(masks), overlapping_pairs=overlaps,
               unexplained_runs=unexplained)
    sizes = np.bincount(pd.factorize(labels)[0])
    out["size_min"], out["size_max"] = int(sizes.min()), int(sizes.max())
    if gt is not None:
        # region-majority binary prediction; runs in overlaps -> nearest box order; rest -> majority
        pred = np.full(len(X), -1)
        for c, m in masks.items():
            maj = int(np.round(gt[labels == c].mean()))
            pred[m & (pred == -1)] = maj
        pred[pred == -1] = int(np.round(gt.mean()))
        out["gt_kappa"] = float(cohen_kappa_score(gt, pred))
        out["gs_recall"] = float(((pred == 0) & (gt == 0)).sum() / max((gt == 0).sum(), 1))
    return out


def evaluate_cart(X, labels, name, gt=None):
    cart = DecisionTreeClassifier(min_samples_leaf=MIN_MASS, random_state=RNG)
    cart.fit(X, labels)
    leaves = cart.apply(X)
    pred_class = cart.predict(X)
    rows = []
    for c in np.unique(labels):
        union = np.isin(leaves, np.unique(leaves[pred_class == c]))
        tp = int((union & (labels == c)).sum())
        rows.append(dict(cluster=int(c), n=int((labels == c).sum()),
                         coverage=tp / max((labels == c).sum(), 1),
                         density=tp / max(union.sum(), 1)))
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / f"composition_{name}.csv", index=False)
    out = dict(method=name, k=len(np.unique(labels)),
               macro_coverage=float(comp["coverage"].mean()),
               macro_density=float(comp["density"].mean()),
               mean_res_dims=float(cart.get_depth()),  # depth as complexity proxy
               n_regions=int(cart.get_n_leaves()), overlapping_pairs=0,
               unexplained_runs=0)
    sizes = np.bincount(pd.factorize(labels)[0])
    out["size_min"], out["size_max"] = int(sizes.min()), int(sizes.max())
    if gt is not None:
        leaf_maj = {l: int(np.round(gt[leaves == l].mean())) for l in np.unique(leaves)}
        pred = np.array([leaf_maj[l] for l in leaves])
        out["gt_kappa"] = float(cohen_kappa_score(gt, pred))
        out["gs_recall"] = float(((pred == 0) & (gt == 0)).sum() / max((gt == 0).sum(), 1))
    return out


def cid_matrix(Y):  # complexity-invariant distance (steinmann2020)
    N = Y.shape[0]
    flat = Y.reshape(N, -1)
    ce = np.sqrt(((np.diff(Y, axis=2)) ** 2).sum(axis=(1, 2)))
    ed = np.sqrt(((flat[:, None, :] - flat[None, :, :]) ** 2).sum(-1))
    cf = np.maximum(ce[:, None], ce[None, :]) / np.maximum(
        np.minimum(ce[:, None], ce[None, :]), 1e-12)
    return ed * cf


def main():
    res = sdlib.run_case(CASE, seed=0)  # cached
    X = res["X"].reset_index(drop=True).astype(float)  # int cols break PRIM under pandas 3
    D = res["dsum"]
    ours_leaves = res["leaf_ids"]
    gt = None
    if CASE == "teacup":
        gt = (X["temperature_adjustment_delay"] < 4 * X["perception_delay"]).astype(int).values

    k_ours = len(np.unique(ours_leaves))
    rows = []

    # --- ours (by construction: leaves are the rules)
    ours = dict(method="ours_single_pass", k=k_ours, macro_coverage=1.0, macro_density=1.0,
                mean_res_dims=float(np.mean([res["rules"][l].count("\n") + 1
                                             for l in res["rules"]])),
                n_regions=k_ours, overlapping_pairs=0, unexplained_runs=0)
    sizes = np.bincount(pd.factorize(ours_leaves)[0])
    ours["size_min"], ours["size_max"] = int(sizes.min()), int(sizes.max())
    if gt is not None:
        lm = {l: int(np.round(gt[ours_leaves == l].mean())) for l in np.unique(ours_leaves)}
        pred = np.array([lm[l] for l in ours_leaves])
        ours["gt_kappa"] = float(cohen_kappa_score(gt, pred))
        ours["gs_recall"] = float(((pred == 0) & (gt == 0)).sum() / max((gt == 0).sum(), 1))
    rows.append(ours)

    # --- silhouette-selected k on the DTW matrix
    sil = {}
    for k in range(2, 21):
        lab = km.fasterpam(D, k, random_state=RNG).labels
        sil[k] = silhouette_score(D, lab, metric="precomputed")
    k_sil = max(sil, key=sil.get)
    pd.Series(sil).to_csv(OUT / "silhouette_by_k.csv")
    print(f"[e2:{CASE}] silhouette-selected k = {k_sil} (sil={sil[k_sil]:.3f}); "
          f"k={k_ours} sil={sil.get(k_ours, float('nan')):.3f}", flush=True)

    # --- two-stage baselines
    for k in sorted({k_ours, k_sil}):
        kml = km.fasterpam(D, k, random_state=RNG).labels.astype(int)
        rows.append(evaluate_two_stage(X, kml, f"kmedoids{k}_PRIM", gt))
        rows.append(evaluate_cart(X, kml, f"kmedoids{k}_CART", gt))
        hl = fcluster(linkage(squareform(D, checks=False), method="average"),
                      t=k, criterion="maxclust").astype(int)
        rows.append(evaluate_two_stage(X, hl, f"hier{k}_PRIM", gt))

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "method_table.csv", index=False)
    print(tab.round(3).to_string(index=False), flush=True)

    # --- partition-quality note: silhouette of ours vs free clustering at same k
    sil_ours = silhouette_score(D, ours_leaves, metric="precomputed")
    with open(OUT / "silhouette_note.json", "w") as f:
        json.dump(dict(sil_ours=float(sil_ours), sil_kmedoids_at_k=float(sil.get(k_ours)),
                       k=k_ours, k_sil=int(k_sil), sil_at_k_sil=float(sil[k_sil])), f, indent=1)
    print(f"[e2:{CASE}] silhouette ours={sil_ours:.3f} vs kmedoids@k={sil.get(k_ours):.3f}",
          flush=True)

    # --- ablations: distance variants -> partition sensitivity (k=k_ours medoids)
    z = np.load(sdlib.CACHE / f"{CASE}_s0_{'tied' if CASE=='world3' else 'std'}_sim.npz")
    Yr = z["Y_dtw"].astype(np.float64)
    Yn = sdlib.stage2.normalize_outputs(Yr.copy(), "standardize")
    ref = km.fasterpam(D, k_ours, random_state=RNG).labels
    abl = []
    variants = {}
    N, A, T = Yn.shape
    flat = Yn.reshape(N, -1)
    variants["euclidean"] = np.sqrt(((flat[:, None, :] - flat[None, :, :]) ** 2).sum(-1))
    variants["cid"] = cid_matrix(Yn)
    # per-variable median-normalized DTW sum
    axes = [sdlib.stage2.dtw_pairwise_1d(Yn[:, a, :]).values for a in range(A)]
    variants["dtw_axis_norm"] = sum(ax / np.median(ax[np.triu_indices(N, 1)]) for ax in axes)
    for name, Dv in variants.items():
        lab = km.fasterpam(Dv, k_ours, random_state=RNG).labels
        row = dict(variant=name, ari_vs_dtw_kmedoids=float(adjusted_rand_score(ref, lab)),
                   ari_vs_ours=float(adjusted_rand_score(ours_leaves, lab)))
        if gt is not None:
            lm = {l: int(np.round(gt[lab == l].mean())) for l in np.unique(lab)}
            row["gt_kappa"] = float(cohen_kappa_score(gt, [lm[l] for l in lab]))
        abl.append(row)
    # also our own DTW k-medoids as the reference row
    row0 = dict(variant="dtw_sum(ref)", ari_vs_dtw_kmedoids=1.0,
                ari_vs_ours=float(adjusted_rand_score(ours_leaves, ref)))
    if gt is not None:
        lm = {l: int(np.round(gt[ref == l].mean())) for l in np.unique(ref)}
        row0["gt_kappa"] = float(cohen_kappa_score(gt, [lm[l] for l in ref]))
    abl.insert(0, row0)
    at = pd.DataFrame(abl)
    at.to_csv(OUT / "ablation_table.csv", index=False)
    print(at.round(3).to_string(index=False), flush=True)
    print(f"[saved] {OUT}/method_table.csv, ablation_table.csv, composition_*.csv")


if __name__ == "__main__":
    main()
