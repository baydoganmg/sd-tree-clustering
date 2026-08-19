"""Fix-wave construct-validity experiments for the World3 experiments.

Subcommands (run from experiments/ with the sdtc python):
  prep  exp1  exp2  exp3  exp4  exp5  exp6

All outputs land under experiments/results/validity/. Every experiment prints
progress per unit and appends rows incrementally so partial results survive
a crash and are visible mid-run.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REV = Path("/media/baydogan/files/Research/SD/TugrulMelis/TreeClustering_Article_Final/experiments")
sys.path.insert(0, str(REV))
import sdlib  # noqa: E402  (also puts original_code/Clustering_W3-main on sys.path)
import mt_tree  # noqa: E402

from sklearn.metrics import adjusted_rand_score  # noqa: E402

FIX = sdlib.RESULTS / "validity"
FIX.mkdir(parents=True, exist_ok=True)

AXIS_W3 = ["POP", "IO", "IOPC", "PPOL"]
POLICY_COLS = {"policy_year", "zero_population_growth_time",
               "fertility_control_effectiveness_time"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit(X, dsum, weights=(1.0, 0.1, 0.1), max_depth=4, min_leaf=30):
    """Minimal mirror of sdlib.fit_tree (skips medoid/rule extraction)."""
    dist_df = pd.DataFrame(dsum, index=X.index, columns=X.index)
    tree = mt_tree.TreeForecast(
        target_type="multi", max_features=None, max_target=1, max_depth=max_depth,
        min_samples_leaf=min_leaf, min_samples_split=min_leaf, split_style="custom",
        target_diff=False, lambda_decay=0.5, obj_weights=np.array(weights), verbose=False)
    tree.fit(X, dist_df)
    leaf = np.asarray(tree.apply(X, max_depth)).astype(int)
    return tree, leaf


# ---------------------------------------------------------------- references
def load_ref_w3():
    """Reference World3 partition: seed 0, tied policies, merged features."""
    xf, lf = FIX / "ref_w3_X_merged.csv", FIX / "ref_w3_leaf_ids.npy"
    if xf.exists() and lf.exists():
        X = pd.read_csv(xf)
        leaf = np.load(lf)
    else:
        res = sdlib.run_case("world3", seed=0, policy_mode="tied", features_mode="merged")
        X = res["X"].reset_index(drop=True)
        leaf = np.asarray(res["leaf_ids"]).astype(int)
        X.to_csv(xf, index=False)
        np.save(lf, leaf)
        log(f"ref world3 merged: {X.shape[1]} features, {len(np.unique(leaf))} leaves")
    dsum = np.load(sdlib.CACHE / "world3_s0_tied_dtw.npz")["dsum"]
    return X, leaf, dsum


def load_ref_teacup():
    xf, lf = FIX / "ref_teacup_X.csv", FIX / "ref_teacup_leaf_ids.npy"
    if xf.exists() and lf.exists():
        X = pd.read_csv(xf)
        leaf = np.load(lf)
    else:
        res = sdlib.run_case("teacup", seed=0)
        X = res["X"].reset_index(drop=True)
        leaf = np.asarray(res["leaf_ids"]).astype(int)
        X.to_csv(xf, index=False)
        np.save(lf, leaf)
        log(f"ref teacup: {X.shape[1]} features, {len(np.unique(leaf))} leaves")
    dsum = np.load(sdlib.CACHE / "teacup_s0_std_dtw.npz")["dsum"]
    return X, leaf, dsum


def prep():
    X, leaf, dsum = load_ref_w3()
    log(f"world3 ref ready: X={X.shape}, leaves={len(np.unique(leaf))}, dsum={dsum.shape}")
    Xt, lt, dt_ = load_ref_teacup()
    log(f"teacup ref ready: X={Xt.shape}, leaves={len(np.unique(lt))}, dsum={dt_.shape}")


# ---------------------------------------------------------------- exp1
def exp1():
    """Permute-and-refit importance on the 8 merged World3 features."""
    X, ref, dsum = load_ref_w3()
    detail = FIX / "permute_refit_importance_detail.csv"
    done = set()
    if detail.exists():
        d0 = pd.read_csv(detail)
        done = set(zip(d0["feature"], d0["rep_seed"]))
    else:
        detail.write_text("feature,rep_seed,ari,n_leaves,fit_seconds\n")
    for feat in X.columns:
        for s in (11, 12, 13):
            if (feat, s) in done:
                continue
            rng = np.random.default_rng(s)
            Xp = X.copy()
            Xp[feat] = rng.permutation(Xp[feat].to_numpy())
            t0 = time.time()
            _, leaf = fit(Xp, dsum)
            dt = time.time() - t0
            ari = adjusted_rand_score(ref, leaf)
            with open(detail, "a") as f:
                f.write(f"{feat},{s},{ari:.6f},{len(np.unique(leaf))},{dt:.1f}\n")
            log(f"exp1 {feat} rep{s}: ARI={ari:.4f} leaves={len(np.unique(leaf))} ({dt:.1f}s)")
    d = pd.read_csv(detail)
    agg = (d.groupby("feature", sort=False)
             .agg(mean_ari=("ari", "mean"), std_ari=("ari", "std"), n_reps=("ari", "size"))
             .reset_index())
    agg["ari_drop"] = 1.0 - agg["mean_ari"]
    agg = agg.sort_values("ari_drop", ascending=False)
    agg.to_csv(FIX / "permute_refit_importance.csv", index=False)
    log("exp1 done ->\n" + agg.to_string(index=False))


# ---------------------------------------------------------------- exp2
def exp2():
    """Mantel-style Spearman association of per-param distances vs DTW distances."""
    from scipy.stats import rankdata
    X, _, dsum = load_ref_w3()
    rng = np.random.default_rng(7)
    idx = np.sort(rng.choice(len(X), 200, replace=False))
    iu = np.triu_indices(len(idx), 1)
    ddtw = dsum[np.ix_(idx, idx)][iu]
    r_dtw = rankdata(ddtw)
    r_dtw = (r_dtw - r_dtw.mean()) / r_dtw.std()
    out = FIX / "mantel_per_param.csv"
    done = set()
    if out.exists():
        done = set(pd.read_csv(out)["feature"])
    else:
        out.write_text("feature,spearman_rho,p_perm,n_pairs,n_perm\n")
    n_perm = 999
    for fi, feat in enumerate(X.columns):
        if feat in done:
            continue
        t0 = time.time()
        v = X[feat].to_numpy()[idx].astype(float)
        dp = np.abs(v[iu[0]] - v[iu[1]])
        r = rankdata(dp)
        r = (r - r.mean()) / r.std()
        rho = float(np.mean(r * r_dtw))
        prng = np.random.default_rng(1000 + fi)
        P = np.stack([prng.permutation(v) for _ in range(n_perm)])
        DP = np.abs(P[:, iu[0]] - P[:, iu[1]])
        R = rankdata(DP, axis=1).astype(np.float64)
        R -= R.mean(axis=1, keepdims=True)
        R /= R.std(axis=1, keepdims=True)
        rho_perm = R @ r_dtw / r_dtw.size
        p = (1.0 + float(np.sum(rho_perm >= rho))) / (n_perm + 1.0)
        with open(out, "a") as f:
            f.write(f"{feat},{rho:.6f},{p:.4f},{ddtw.size},{n_perm}\n")
        log(f"exp2 {feat}: rho={rho:.4f} p={p:.4f} ({time.time()-t0:.0f}s)")
    log("exp2 done -> " + str(out))


# ---------------------------------------------------------------- exp3
def walk_census(tree):
    census = {}

    def walk(node):
        if node is None or node.is_terminal:
            return
        census[node.column_name] = census.get(node.column_name, 0) + 1
        walk(node.left)
        walk(node.right)

    walk(tree.Tree)
    return census


def exp3():
    """Shape-lens World3: per-series (min-max) normalization before DTW."""
    X, ref, _ = load_ref_w3()
    Y = np.load(sdlib.CACHE / "world3_s0_tied_sim.npz")["Y_dtw"]
    log(f"exp3 Y loaded {Y.shape}; computing shape DTW (cached to world3_s0_shape_dtw.npz)")
    t0 = time.time()
    dsum_shape, _axes = sdlib.compute_dtw(Y, AXIS_W3, "world3_s0_shape",
                                          norm_mode="per_series")
    log(f"exp3 shape DTW ready in {time.time()-t0:.0f}s")
    t0 = time.time()
    tree, leaf = fit(X, dsum_shape)
    ari = adjusted_rand_score(ref, leaf)
    census = walk_census(tree)
    res = dict(n_leaves=int(len(np.unique(leaf))),
               ari_vs_amplitude_reference=float(ari),
               split_census=census,
               n_internal_nodes=int(sum(census.values())),
               fit_seconds=round(time.time() - t0, 1))
    with open(FIX / "w3_shape_lens.json", "w") as f:
        json.dump(res, f, indent=1)
    pd.DataFrame(sorted(census.items(), key=lambda kv: -kv[1]),
                 columns=["variable", "n_splits"]).to_csv(FIX / "w3_shape_lens.csv",
                                                          index=False)
    np.save(FIX / "w3_shape_leaf_ids.npy", leaf)
    log(f"exp3 done: leaves={res['n_leaves']} ARI={ari:.4f} census={census}")


# ---------------------------------------------------------------- exp4
WEIGHTS = [(1.0, 0.1, 0.1), (1.0, 0.5, 0.5), (1.0, 0.0, 0.0), (0.5, 1.0, 1.0)]


def exp4():
    """Objective-weights ablation on World3 (merged) and teacup seed-0 trees."""
    out = FIX / "weights_ablation.csv"
    done = set()
    if out.exists():
        d0 = pd.read_csv(out)
        done = set(zip(d0["case"], d0["weights"]))
    else:
        out.write_text("case,weights,n_leaves,ari_vs_default,fit_seconds\n")
    Xw, refw, dsw = load_ref_w3()
    Xt, reft, dst = load_ref_teacup()
    for case, Xc, refc, dsumc in [("world3", Xw, refw, dsw), ("teacup", Xt, reft, dst)]:
        for w in WEIGHTS:
            wtag = f"{w[0]}/{w[1]}/{w[2]}"
            if (case, wtag) in done:
                continue
            t0 = time.time()
            _, leaf = fit(Xc, dsumc, weights=w)
            dt = time.time() - t0
            ari = adjusted_rand_score(refc, leaf)
            with open(out, "a") as f:
                f.write(f"{case},{wtag},{len(np.unique(leaf))},{ari:.6f},{dt:.1f}\n")
            log(f"exp4 {case} w={wtag}: leaves={len(np.unique(leaf))} ARI={ari:.4f} ({dt:.1f}s)")
    log("exp4 done -> " + str(out))


# ---------------------------------------------------------------- exp5
def exp5():
    """Cross-seed stability of the 10 paper-feature World3 trees on a valid grid."""
    resolve = sdlib.name_resolver("world3")
    cols = list(pd.read_csv(sdlib.RESULTS / "world3_s0" / "params.csv", nrows=1).columns)
    n = 3000
    rng = np.random.default_rng(12345)
    g = {}
    for k, v in sdlib.W3_BOUNDS_USER.items():
        lo, hi = float(v[0]), float(v[1])
        g[resolve(k)] = rng.uniform(lo, hi, n)
    pol = rng.choice(sdlib.W3_YEAR_CHOICES, size=n, replace=True).astype(int)
    llp = rng.choice(sdlib.W3_YEAR_CHOICES, size=n, replace=True).astype(int)
    g[resolve("policy_year")] = pol
    g[resolve("zero_population_growth_time")] = pol  # tie preserved
    g[resolve("fertility_control_effectiveness_time")] = pol
    g[resolve("land_life_policy_implementation_time")] = llp
    grid = pd.DataFrame(g)[cols]  # exact paper column order (apply() is positional)
    grid.to_csv(FIX / "w3_valid_grid.csv", index=False)
    log(f"exp5 valid grid built: {grid.shape}, cols={cols}")

    lab_f = FIX / "w3_valid_grid_labels.csv"
    labels = pd.read_csv(lab_f) if lab_f.exists() else pd.DataFrame(index=range(n))
    for k in range(10):
        col = f"seed{k}"
        if col in labels.columns:
            continue
        t0 = time.time()
        res = sdlib.run_case("world3", seed=k)  # cached sim+DTW; refits paper tree
        lab = np.asarray(res["tree"].apply(grid, 4)).astype(int)
        labels[col] = lab
        labels.to_csv(lab_f, index=False)
        log(f"exp5 seed {k}: {len(np.unique(lab))} occupied leaves on grid "
            f"({time.time()-t0:.0f}s)")
    M = np.eye(10)
    for i in range(10):
        for j in range(i + 1, 10):
            M[i, j] = M[j, i] = adjusted_rand_score(labels[f"seed{i}"], labels[f"seed{j}"])
    dfm = pd.DataFrame(M, index=[f"seed{i}" for i in range(10)],
                       columns=[f"seed{i}" for i in range(10)])
    dfm.to_csv(FIX / "w3_valid_grid_ari.csv")
    off = M[np.triu_indices(10, 1)]
    summ = dict(mean=float(off.mean()), min=float(off.min()), max=float(off.max()),
                n_pairs=int(off.size), grid_n=n, grid_seed=12345)
    with open(FIX / "w3_valid_grid_ari_summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    log(f"exp5 done: pairwise ARI mean={summ['mean']:.3f} "
        f"min={summ['min']:.3f} max={summ['max']:.3f}")


# ---------------------------------------------------------------- exp6
NUM = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
LINE_RE = re.compile(
    rf"^(?:•\s*)?(?:({NUM})\s*(?:<|≤|<=)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*(<|≤|<=|>|≥|>=)\s*({NUM})\s*$")


def parse_leaf(text):
    """-> dict name -> (low, high) from '• a < name ≤ b' / '• name ≤ b' / '• name > a'."""
    bounds = {}
    for line in str(text).replace("\\n", "\n").split("\n"):
        line = line.strip()
        if not line:
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        low_v, name, op, val = m.groups()
        lo, hi = bounds.get(name, (-np.inf, np.inf))
        if low_v is not None:
            lo = max(lo, float(low_v))
        if op in ("<", "≤", "<="):
            hi = min(hi, float(val))
        else:
            lo = max(lo, float(val))
        bounds[name] = (lo, hi)
    return bounds


def exp6(fam_ub=1.45):
    """Does the low-fertility branch split on a policy-timing column, per seed?"""
    rows = []
    for k in range(10):
        rules = json.load(open(sdlib.RESULTS / f"world3_s{k}" / "rules.json"))
        low_leaves, pol_cols = 0, set()
        min_fam_ub = np.inf
        for leaf_name, text in rules.items():
            b = parse_leaf(text)
            fam = b.get("desired_completed_family_size_normal")
            if fam is None:
                continue
            min_fam_ub = min(min_fam_ub, fam[1])
            if fam[1] <= fam_ub:
                low_leaves += 1
                pol_cols |= (set(b) & POLICY_COLS)
        rows.append(dict(seed=k,
                         has_low_fertility_policy_split=bool(pol_cols),
                         splitting_column=";".join(sorted(pol_cols)),
                         n_low_fertility_leaves=low_leaves,
                         min_family_size_upper_bound=(None if np.isinf(min_fam_ub)
                                                      else round(min_fam_ub, 4))))
        log(f"exp6 seed {k}: low-fert leaves={low_leaves} policy_split={bool(pol_cols)} "
            f"({';'.join(sorted(pol_cols)) or '-'})")
    df = pd.DataFrame(rows)
    df.to_csv(FIX / "narrative_recurrence.csv", index=False)
    frac = df["has_low_fertility_policy_split"].mean()
    log(f"exp6 done: recurrence fraction = {frac:.2f} ({int(df['has_low_fertility_policy_split'].sum())}/10)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6"])
    args = ap.parse_args()
    t0 = time.time()
    {"prep": prep, "exp1": exp1, "exp2": exp2, "exp3": exp3,
     "exp4": exp4, "exp5": exp5, "exp6": exp6}[args.cmd]()
    log(f"{args.cmd} finished in {time.time()-t0:.0f}s")
