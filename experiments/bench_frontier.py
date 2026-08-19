"""Supervised frontier (teacup): how well do PRIM / CART / 1-NN-DTW do when
handed the TRUE analytical label (osc <=> tad < 4*pd) as a supervised target?

This is the upper bound for supervised rule induction given a perfect label — our method
never sees the label. Seeds 0..19 for the kappa distribution; seed 1 is the anchor
(box limits + rule text logged). PRIM is run in both orientations (target=osc and
target=gs/non-osc) under the same F-max, mass>=30 convention as the baselines;
CART with min_samples_leaf=30; 1-NN-DTW is leave-one-out on the cached DTW sum matrix.

Writes results/bench/supervised_frontier.csv (per-seed long) incrementally
+ supervised_frontier_summary.csv (mean +/- sd per method).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlib  # noqa: E402

OUT = sdlib.RESULTS / "bench"
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / "supervised_frontier.csv"
MIN_MASS = 30
PEEL_ALPHA = 0.05
RNG = 0
SEEDS = range(20)


# ---- from e2_baselines.py + dump-box fix (see bench_allseed.py header comment);
# box limits additionally returned ---------------------------------------------
def prim_box_for(X, y_bool, n_min):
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
    lims_out = {}
    for col in X.columns:
        lo, hi = lims[col].iloc[0], lims[col].iloc[1]
        full_lo, full_hi = X[col].min(), X[col].max()
        if lo > full_lo or hi < full_hi:
            res_dims += 1
            lims_out[col] = [float(lo), float(hi)]
        inside &= (X[col] >= lo) & (X[col] <= hi)
    return dict(coverage=float(row["coverage"]), density=float(row["density"]),
                res_dims=int(res_dims), inside=inside, lims=lims_out)
# ---- end copied helper -----------------------------------------------------------


def binary_stats(gt, pred):
    """kappa + per-class coverage(recall)/density(precision) of the osc class (1)."""
    kap = float(cohen_kappa_score(gt, pred))
    cov1 = float(((pred == 1) & (gt == 1)).sum() / max((gt == 1).sum(), 1))
    den1 = float(((pred == 1) & (gt == 1)).sum() / max((pred == 1).sum(), 1))
    rec0 = float(((pred == 0) & (gt == 0)).sum() / max((gt == 0).sum(), 1))
    acc = float((pred == gt).mean())
    return kap, cov1, den1, rec0, acc


def one_seed(seed, anchor=False):
    X = pd.read_csv(sdlib.RESULTS / f"teacup_s{seed}" / "params.csv").astype(float)
    gt = (X["temperature_adjustment_delay"] < 4 * X["perception_delay"]).astype(int).values
    D = np.load(sdlib.CACHE / f"teacup_s{seed}_std_dtw.npz")["dsum"].astype(np.float64)
    rows = []

    # PRIM directly on the label, target = osc (majority, ~91%)
    r = prim_box_for(X, gt == 1, MIN_MASS)
    pred = np.where(r["inside"], 1, 0)
    kap, cov1, den1, rec0, acc = binary_stats(gt, pred)
    rows.append(dict(seed=seed, method="PRIM_on_label_osc", n_boxes_or_leaves=1,
                     n_rules=r["res_dims"], box_coverage=r["coverage"],
                     box_density=r["density"], kappa=kap, osc_coverage=cov1,
                     osc_density=den1, gs_recall=rec0, accuracy=acc))
    if anchor:
        print(f"[anchor s{seed}] PRIM osc box lims: {json.dumps(r['lims'])}", flush=True)

    # PRIM on the label, target = gs / non-osc (the decision-relevant minority, ~9%)
    r = prim_box_for(X, gt == 0, MIN_MASS)
    pred = np.where(r["inside"], 0, 1)
    kap, cov1, den1, rec0, acc = binary_stats(gt, pred)
    rows.append(dict(seed=seed, method="PRIM_on_label_gs", n_boxes_or_leaves=1,
                     n_rules=r["res_dims"], box_coverage=r["coverage"],
                     box_density=r["density"], kappa=kap, osc_coverage=cov1,
                     osc_density=den1, gs_recall=rec0, accuracy=acc))
    if anchor:
        print(f"[anchor s{seed}] PRIM gs box lims: {json.dumps(r['lims'])}", flush=True)

    # CART directly on the label
    cart = DecisionTreeClassifier(min_samples_leaf=MIN_MASS, random_state=RNG).fit(X, gt)
    pred = cart.predict(X)
    kap, cov1, den1, rec0, acc = binary_stats(gt, pred)
    rows.append(dict(seed=seed, method="CART_on_label",
                     n_boxes_or_leaves=int(cart.get_n_leaves()),
                     n_rules=int(cart.get_depth()), box_coverage=np.nan,
                     box_density=np.nan, kappa=kap, osc_coverage=cov1,
                     osc_density=den1, gs_recall=rec0, accuracy=acc))
    if anchor:
        from sklearn.tree import export_text
        print(f"[anchor s{seed}] CART rules:\n"
              + export_text(cart, feature_names=list(X.columns)), flush=True)

    # 1-NN-DTW leave-one-out on the cached DTW matrix (no rules at all: pure metric)
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    pred = gt[np.argmin(Dm, axis=1)]
    kap, cov1, den1, rec0, acc = binary_stats(gt, pred)
    rows.append(dict(seed=seed, method="1NN_DTW_LOO", n_boxes_or_leaves=np.nan,
                     n_rules=np.nan, box_coverage=np.nan, box_density=np.nan,
                     kappa=kap, osc_coverage=cov1, osc_density=den1,
                     gs_recall=rec0, accuracy=acc))
    return rows


def main():
    t0 = time.time()
    if CSV.exists():
        CSV.unlink()  # cheap enough to always recompute in full
    for seed in SEEDS:
        rows = one_seed(seed, anchor=(seed == 1))
        pd.DataFrame(rows).to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
        k = {r["method"]: r["kappa"] for r in rows}
        print(f"[bench2] teacup s{seed}: kappa PRIMosc={k['PRIM_on_label_osc']:.3f} "
              f"PRIMgs={k['PRIM_on_label_gs']:.3f} CART={k['CART_on_label']:.3f} "
              f"1NN={k['1NN_DTW_LOO']:.3f}", flush=True)
    long = pd.read_csv(CSV)
    summ = (long.groupby("method")
            .agg(n_seeds=("seed", "size"),
                 kappa_mean=("kappa", "mean"), kappa_sd=("kappa", "std"),
                 osc_cov_mean=("osc_coverage", "mean"), osc_den_mean=("osc_density", "mean"),
                 gs_recall_mean=("gs_recall", "mean"), acc_mean=("accuracy", "mean"),
                 leaves_mean=("n_boxes_or_leaves", "mean"), rules_mean=("n_rules", "mean"))
            .reset_index())
    summ.to_csv(OUT / "supervised_frontier_summary.csv", index=False)
    print(summ.round(3).to_string(index=False), flush=True)
    print(f"[bench2] DONE in {time.time()-t0:.0f}s -> {CSV}", flush=True)


if __name__ == "__main__":
    main()
