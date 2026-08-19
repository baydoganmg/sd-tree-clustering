"""All-replication comparison (every cached seed, not just seed 0).

Per (case, seed): (a) our single-pass DTW tree, (b) k-medoids(k=15)+PRIM (F-max convention),
(c) k-medoids(k=15)+CART — macro coverage, macro density, n_regions, overlapping box pairs.
Teacup additionally decomposes the boundary kappa (osc <=> tad < 4*pd):
  ours (leaf-majority) / FREE k-medoids clusters (cluster-majority BEFORE any rule induction;
  isolates clustering failure from rule-language failure) / PRIM-box prediction / CART.

Seeds: teacup 0..19, world3 0..9, invwf 0..9 (all sims+DTW cached; trees are refit, seconds).
Helper functions copied verbatim from e2_baselines.py (MIN_MASS=30, PEEL_ALPHA=0.05, F-max
box selection subject to mass >= MIN_MASS); composition CSVs are not re-emitted.

Incremental: one row block appended to allseed_per_seed.csv per completed seed; the
aggregate table allseed_comparison.csv (mean +/- sd per case x method) is rewritten each time.

Usage: python bench_allseed.py            # all three cases, sequential
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kmedoids as km  # noqa: E402
import sdlib  # noqa: E402

OUT = sdlib.RESULTS / "bench"
OUT.mkdir(parents=True, exist_ok=True)
LONG = OUT / "allseed_per_seed.csv"
AGG = OUT / "allseed_comparison.csv"
MIN_MASS = 30
PEEL_ALPHA = 0.05
RNG = 0
K_BASE = 15  # panel convention: k-medoids at k=15 (matches our typical leaf count)
PLAN = [("teacup", range(20)), ("world3", range(10)), ("invwf", range(10))]
METRICS = ["macro_coverage", "macro_density", "n_regions", "overlapping_pairs",
           "unexplained_runs", "gt_kappa", "gs_recall"]
COLS = ["case", "seed", "method", "k", "macro_coverage", "macro_density", "mean_res_dims",
        "n_regions", "overlapping_pairs", "unexplained_runs", "size_min", "size_max",
        "gt_kappa", "gs_recall"]  # fixed schema: world3/invwf rows lack kappa -> NaN, aligned


# ---- from e2_baselines.py, ONE deliberate fix (documented in FINDINGS) -----------
# e2 called p.find_box(), which discards the peeled box and returns an UNRESTRICTED
# "dump box" whenever final density < threshold(=0.999) — an ema-workbench acceptance
# gate, not a property of PRIM. That handicapped one-vs-rest PRIM (11/12 teacup-s0
# boxes were dump boxes). Here we run _peel/_paste directly so PRIM always yields its
# genuine peeling trajectory; F-max selection (mass >= n_min) is unchanged, and boxes
# that passed the old gate are bit-identical.
def prim_box_for(X, y_bool, n_min):
    """PRIM one-vs-rest with mechanical box selection: max F(coverage,density) subject to
    mass >= n_min. Returns dict(coverage, density, res_dims, members_mask)."""
    from ema_workbench.analysis import prim as ema_prim
    from ema_workbench.analysis import scenario_discovery_util as sdutil
    p = ema_prim.Prim(X, y_bool.astype(int), threshold=0.999, peel_alpha=PEEL_ALPHA,
                      mass_min=n_min / len(X), mode=sdutil.RuleInductionType.BINARY)
    p._update_yi_remaining(p)
    box = ema_prim.PrimBox(p, p.box_init, p.yi_remaining[:])
    box = p._peel(box)
    box = p._paste(box)
    tr = box.peeling_trajectory
    ok = tr[tr["mass"] * len(X) >= n_min]
    if ok.empty:
        ok = tr.iloc[[0]]
    i = int((2 * ok["coverage"] * ok["density"] /
             (ok["coverage"] + ok["density"]).replace(0, np.inf)).idxmax())
    box.select(i)
    row = tr.loc[i]
    lims = box.box_lims[i] if isinstance(box.box_lims, list) else box.box_lims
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
    """One-vs-rest PRIM per cluster label; macro metrics + overlap (e2 recipe, no CSV dump)."""
    labs = np.unique(labels)
    rows, masks = [], {}
    for c in labs:
        y = (labels == c)
        if y.sum() < MIN_MASS:
            rows.append(dict(cluster=int(c), n=int(y.sum()), coverage=np.nan,
                             density=np.nan, res_dims=np.nan))
            continue
        r = prim_box_for(X, y, MIN_MASS)
        masks[int(c)] = r["inside"]
        rows.append(dict(cluster=int(c), n=int(y.sum()), coverage=r["coverage"],
                         density=r["density"], res_dims=r["res_dims"]))
    comp = pd.DataFrame(rows)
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
    out = dict(method=name, k=len(np.unique(labels)),
               macro_coverage=float(comp["coverage"].mean()),
               macro_density=float(comp["density"].mean()),
               mean_res_dims=float(cart.get_depth()),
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
# ---- end copied helpers ----------------------------------------------------------


def majority_kappa(gt, labels):
    """Kappa of the label-majority predictor (clusters/leaves as-is, no rule induction)."""
    lm = {l: int(np.round(gt[labels == l].mean())) for l in np.unique(labels)}
    pred = np.array([lm[l] for l in labels])
    return (float(cohen_kappa_score(gt, pred)),
            float(((pred == 0) & (gt == 0)).sum() / max((gt == 0).sum(), 1)))


def one_seed(case, seed):
    res = sdlib.run_case(case, seed=seed)  # sims + DTW cached; tree refit (seconds)
    X = res["X"].reset_index(drop=True).astype(float)  # int cols break PRIM under pandas 3
    D = res["dsum"]
    ours_leaves = res["leaf_ids"]
    gt = None
    if case == "teacup":
        gt = (X["temperature_adjustment_delay"] < 4 * X["perception_delay"]).astype(int).values

    rows = []
    # (a) ours — leaves ARE the regions: disjoint + exhaustive by construction
    k_ours = len(np.unique(ours_leaves))
    ours = dict(method="ours_single_pass", k=k_ours, macro_coverage=1.0, macro_density=1.0,
                mean_res_dims=float(np.mean([res["rules"][l].count("\n") + 1
                                             for l in res["rules"]])),
                n_regions=k_ours, overlapping_pairs=0, unexplained_runs=0)
    sizes = np.bincount(pd.factorize(ours_leaves)[0])
    ours["size_min"], ours["size_max"] = int(sizes.min()), int(sizes.max())
    if gt is not None:
        ours["gt_kappa"], ours["gs_recall"] = majority_kappa(gt, ours_leaves)
    rows.append(ours)

    # (b,c) k-medoids(k=15) two-stage baselines on the SAME DTW matrix
    kml = km.fasterpam(D, K_BASE, random_state=RNG).labels.astype(int)
    if gt is not None:
        # FREE clusters, cluster-majority BEFORE rule induction (clustering-only kappa)
        kap, rec = majority_kappa(gt, kml)
        szs = np.bincount(pd.factorize(kml)[0])
        rows.append(dict(method="kmedoids15_free_clusters", k=K_BASE,
                         macro_coverage=np.nan, macro_density=np.nan,
                         mean_res_dims=np.nan, n_regions=K_BASE, overlapping_pairs=0,
                         unexplained_runs=0, size_min=int(szs.min()), size_max=int(szs.max()),
                         gt_kappa=kap, gs_recall=rec))
    rows.append(evaluate_two_stage(X, kml, "kmedoids15_PRIM", gt))
    rows.append(evaluate_cart(X, kml, "kmedoids15_CART", gt))

    for r in rows:
        r["case"], r["seed"] = case, seed
    return rows


def aggregate():
    long = pd.read_csv(LONG)
    for m in METRICS:  # robustness: never let a stray string column break the reduction
        if m in long:
            long[m] = pd.to_numeric(long[m], errors="coerce")
    recs = []
    for (case, method), g in long.groupby(["case", "method"], sort=False):
        rec = dict(case=case, method=method, n_seeds=len(g))
        for m in METRICS:
            if m in g and g[m].notna().any():
                rec[f"{m}_mean"] = float(g[m].mean())
                rec[f"{m}_sd"] = float(g[m].std(ddof=1))
        recs.append(rec)
    pd.DataFrame(recs).to_csv(AGG, index=False)
    return pd.DataFrame(recs)


def main():
    done = set()
    if LONG.exists():
        prev = pd.read_csv(LONG)
        need = {"teacup": 4, "world3": 3, "invwf": 3}
        cnt = prev.groupby(["case", "seed"]).size()
        done = {(c, s) for (c, s), n in cnt.items() if n >= need[c]}
        print(f"[bench1] resume: {len(done)} (case,seed) pairs already done", flush=True)
    t00 = time.time()
    for case, seeds in PLAN:
        for seed in seeds:
            if (case, seed) in done:
                continue
            t0 = time.time()
            rows = one_seed(case, seed)
            df = pd.DataFrame(rows).reindex(columns=COLS)
            df.to_csv(LONG, mode="a", header=not LONG.exists(), index=False)
            aggregate()
            r = {x["method"]: x for x in rows}
            p, c = r["kmedoids15_PRIM"], r["kmedoids15_CART"]
            msg = (f"[bench1] {case} s{seed} ({time.time()-t0:.0f}s): "
                   f"ours k={r['ours_single_pass']['k']} | "
                   f"PRIM cov={p['macro_coverage']:.3f} dens={p['macro_density']:.3f} "
                   f"ovl={p['overlapping_pairs']} | CART cov={c['macro_coverage']:.3f} "
                   f"dens={c['macro_density']:.3f} leaves={c['n_regions']}")
            if case == "teacup":
                msg += (f" | kappa ours={r['ours_single_pass']['gt_kappa']:.3f} "
                        f"free={r['kmedoids15_free_clusters']['gt_kappa']:.3f} "
                        f"PRIM={p['gt_kappa']:.3f} CART={c['gt_kappa']:.3f}")
            print(msg, flush=True)
    agg = aggregate()
    print(agg.round(3).to_string(index=False), flush=True)
    print(f"[bench1] DONE in {time.time()-t00:.0f}s -> {LONG}, {AGG}", flush=True)


if __name__ == "__main__":
    main()
