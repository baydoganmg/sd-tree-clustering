"""E3 — Multi-seed stability + count-vs-depth + validity.

Per case:
  (a) seeds 0..S-1, fixed hyperparameters: split-variable frequency by depth, threshold
      distributions + percentile CIs, per-seed boundary kappa (teacup), leaf counts;
      pairwise partition ARI on a COMMON parameter grid (trees applied to the same points).
  (b) depth sweep at seed 0: depth 2..6 x min_leaf {20,30,50}: leaf count, silhouette,
      ARI vs the paper config (depth4/leaf30) on the common grid.
Writes results/e3_<case>/: thresholds.csv, var_freq.csv, seed_summary.csv, ari_matrix.csv,
depth_sweep.csv. Incremental: one row appended per completed seed.

Usage: python e3_stability.py <case> <n_seeds>
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, silhouette_score

import sdlib

CASE = sys.argv[1] if len(sys.argv) > 1 else "teacup"
NSEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUT = sdlib.RESULTS / f"e3_{CASE}"
OUT.mkdir(parents=True, exist_ok=True)


def walk_splits(node, rows, depth=0):
    if node is None or getattr(node, "is_terminal", True):
        return
    rows.append(dict(depth=depth, column=int(node.column), threshold=float(node.threshold)))
    walk_splits(node.left, rows, depth + 1)
    walk_splits(node.right, rows, depth + 1)


def common_grid(X):
    """Reference points to compare partitions across seeds (same points, different trees)."""
    rng = np.random.default_rng(12345)
    return pd.DataFrame({c: rng.uniform(X[c].min(), X[c].max(), 3000) for c in X.columns})


def main():
    seed_rows, thr_rows, grid_labels = [], [], {}
    ref_grid = None
    for seed in range(NSEEDS):
        res = sdlib.run_case(CASE, seed=seed)
        X, leaf_ids = res["X"].reset_index(drop=True), res["leaf_ids"]
        if ref_grid is None:
            ref_grid = common_grid(X)
        rows = []
        walk_splits(res["tree"].Tree, rows)
        for r in rows:
            r["seed"] = seed
            r["variable"] = X.columns[r["column"]]
            thr_rows.append(r)
        entry = dict(seed=seed, n_leaves=res["meta"]["n_leaves"],
                     sil=float(silhouette_score(res["dsum"], leaf_ids, metric="precomputed")))
        if CASE == "teacup":
            gt = (X["temperature_adjustment_delay"] < 4 * X["perception_delay"]).astype(int).values
            lm = {l: int(np.round(gt[leaf_ids == l].mean())) for l in np.unique(leaf_ids)}
            pred = np.array([lm[l] for l in leaf_ids])
            entry["gt_kappa"] = float(cohen_kappa_score(gt, pred))
        grid_labels[seed] = np.asarray(res["tree"].apply(ref_grid, res["meta"]["max_depth"]))
        seed_rows.append(entry)
        pd.DataFrame(seed_rows).to_csv(OUT / "seed_summary.csv", index=False)  # incremental
        pd.DataFrame(thr_rows).to_csv(OUT / "thresholds.csv", index=False)
        print(f"[e3:{CASE}] seed {seed}: leaves={entry['n_leaves']} sil={entry['sil']:.3f} "
              + (f"kappa={entry.get('gt_kappa'):.3f}" if CASE == "teacup" else ""), flush=True)

    # pairwise ARI on the common grid
    seeds = sorted(grid_labels)
    ari = np.ones((len(seeds), len(seeds)))
    for i, a in enumerate(seeds):
        for j, b in enumerate(seeds):
            if j > i:
                ari[i, j] = ari[j, i] = adjusted_rand_score(grid_labels[a], grid_labels[b])
    pd.DataFrame(ari, index=seeds, columns=seeds).to_csv(OUT / "ari_matrix.csv")
    tri = ari[np.triu_indices(len(seeds), 1)]
    print(f"[e3:{CASE}] cross-seed partition ARI: mean={tri.mean():.3f} "
          f"min={tri.min():.3f} max={tri.max():.3f}", flush=True)

    # variable-selection frequency by depth + threshold CIs
    T = pd.DataFrame(thr_rows)
    freq = (T.groupby(["depth", "variable"]).size().rename("count").reset_index())
    freq["freq"] = freq["count"] / NSEEDS
    freq.to_csv(OUT / "var_freq.csv", index=False)
    ci = (T.groupby(["depth", "variable"])["threshold"]
          .agg(n="size", median="median",
               q05=lambda s: s.quantile(0.05), q95=lambda s: s.quantile(0.95)).reset_index())
    ci.to_csv(OUT / "threshold_ci.csv", index=False)
    print(ci.round(3).to_string(index=False), flush=True)

    # depth sweep at seed 0
    sweep = []
    res0 = sdlib.run_case(CASE, seed=0)
    X0 = res0["X"].reset_index(drop=True)
    ref_labels = grid_labels[0]
    for depth in range(2, 7):
        for min_leaf in (20, 30, 50):
            sweep_tree, sweep_lids, *_ = sdlib.fit_tree(X0, res0["dsum"], max_depth=depth,
                                                        min_leaf=min_leaf)
            gl = np.asarray(sweep_tree.apply(ref_grid, depth))
            sweep.append(dict(depth=depth, min_leaf=min_leaf,
                              n_leaves=int(len(np.unique(sweep_lids))),
                              sil=float(silhouette_score(res0["dsum"], sweep_lids,
                                                         metric="precomputed"))
                              if len(np.unique(sweep_lids)) > 1 else np.nan,
                              ari_vs_paper=float(adjusted_rand_score(ref_labels, gl))))
            pd.DataFrame(sweep).to_csv(OUT / "depth_sweep.csv", index=False)
            print(f"[e3:{CASE}] sweep d={depth} ml={min_leaf}: leaves={sweep[-1]['n_leaves']} "
                  f"sil={sweep[-1]['sil']:.3f} ari={sweep[-1]['ari_vs_paper']:.3f}", flush=True)
    print(f"[saved] {OUT}/", flush=True)


if __name__ == "__main__":
    main()
