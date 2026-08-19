"""Stressor experiments — temperature adjustment case only.

1. N-convergence sweep: N in {250, 500, 1000, 2000} at seed 1
   -> results/bench/n_sweep.csv (leaf count, root split, depth-1 thresholds,
      boundary kappa via leaf-majority analytical mapping, silhouette)
2. Noise stressor: N=1000 seed 1, iid Gaussian noise on OUTPUT trajectories before
   normalization/DTW, sigma in {0.05, 0.10, 0.20} x per-axis signal SD
   -> results/bench/noise_sweep.csv (leaf count, kappa, ARI vs noise-free partition)
3. Boundary-fuzziness stressor: flip analytical VALIDATION labels near the boundary
   with prob exp(-|margin|/s), s in {0.5, 1.0}; pipeline unchanged, only the
   evaluation is stressed; mean kappa over 20 label draws
   -> results/bench/fuzzy_boundary.csv

All CSVs are written incrementally (one row per completed unit). Progress printed.
Run: nice -n 10 python bench_stressors.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, silhouette_score

import sdlib

OUT = sdlib.RESULTS / "bench"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 1
TAD, PD = "temperature_adjustment_delay", "perception_delay"
CFG = sdlib.CASE_CFG["teacup"]
AXES = CFG["axis_names"]


def log(msg):
    print(f"[bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def analytical_label(grid):
    """Yucel & Barlas 2011: oscillatory (1) iff tad < 4 * pd."""
    return (grid[TAD].values < 4.0 * grid[PD].values).astype(int)


def perp_margin(grid):
    """Signed perpendicular distance to tad = 4*pd (positive = oscillatory side)."""
    return (4.0 * grid[PD].values - grid[TAD].values) / np.sqrt(17.0)


def leaf_majority_pred(leaf_ids, y):
    lm = {int(l): int(np.round(y[leaf_ids == l].mean())) for l in np.unique(leaf_ids)}
    return np.array([lm[int(l)] for l in leaf_ids]), lm


def splits_by_depth(tree, cols):
    rows = []

    def walk(node, depth=0):
        if node is None or getattr(node, "is_terminal", True):
            return
        rows.append(dict(depth=depth, var=cols[int(node.column)],
                         thr=float(node.threshold)))
        walk(node.left, depth + 1)
        walk(node.right, depth + 1)

    walk(tree.Tree)
    return rows


def get_sim(n):
    """Simulate (or load cached) teacup seed-1 ensemble of size n. Returns (grid, Y_dtw)."""
    grid = sdlib.teacup_grid(SEED, n)  # deterministic in (seed, n)
    cands = [sdlib.CACHE / f"teacup_s{SEED}_N{n}_sim.npz"]
    if n == 1000:  # run_case's canonical cache name, if a prior full run exists
        cands.insert(0, sdlib.CACHE / f"teacup_s{SEED}_std_sim.npz")
    for f in cands:
        if f.exists():
            log(f"sim N={n}: cache hit {f.name}")
            return grid, np.load(f)["Y_dtw"]
    resolve = sdlib.name_resolver("teacup")
    targets_py = [resolve(t) for t in CFG["targets_user"]]
    f = cands[-1]
    t0 = time.time()
    _Y_full, Y_dtw = sdlib.simulate("teacup", grid, targets_py, CFG["times"],
                                    workers=12, checkpoint=str(f).replace("_sim.npz", ""))
    np.savez_compressed(f, Y_dtw=Y_dtw)
    log(f"sim N={n}: done in {time.time() - t0:.0f}s")
    return grid, Y_dtw


def dtw_tag(n):
    if n == 1000 and (sdlib.CACHE / f"teacup_s{SEED}_std_dtw.npz").exists():
        return f"teacup_s{SEED}_std"
    return f"teacup_s{SEED}_N{n}"


def fit_and_score(grid, dsum):
    """Default-hyperparameter tree + boundary kappa (leaf-majority analytical) + silhouette."""
    t0 = time.time()
    tree, leaf_ids, _names, _mbl, _mdf = sdlib.fit_tree(grid, dsum)  # depth 4, min_leaf 30
    y = analytical_label(grid)
    pred, lm = leaf_majority_pred(leaf_ids, y)
    sp = splits_by_depth(tree, list(grid.columns))
    root = next(r for r in sp if r["depth"] == 0)
    d1 = [r for r in sp if r["depth"] == 1]
    return dict(tree=tree, leaf_ids=leaf_ids, lm=lm, pred=pred,
                n_leaves=int(len(np.unique(leaf_ids))),
                kappa=float(cohen_kappa_score(y, pred)),
                sil=float(silhouette_score(dsum, leaf_ids, metric="precomputed")),
                root_var=root["var"], root_thr=root["thr"],
                depth1=" | ".join(f"{r['var']}={r['thr']:.3f}" for r in d1),
                fit_s=round(time.time() - t0, 1))


# ---------------------------------------------------------------- experiment 1
def exp1():
    csv = OUT / "n_sweep.csv"
    rows, keep = [], None
    for n in (250, 500, 1000, 2000):
        grid, Y_dtw = get_sim(n)
        t0 = time.time()
        dsum, _axes = sdlib.compute_dtw(Y_dtw, AXES, dtw_tag(n))
        log(f"dtw N={n}: {time.time() - t0:.0f}s (tag {dtw_tag(n)})")
        r = fit_and_score(grid, dsum)
        rows.append(dict(N=n, n_leaves=r["n_leaves"], root_var=r["root_var"],
                         root_thr=round(r["root_thr"], 4), depth1_thresholds=r["depth1"],
                         kappa=round(r["kappa"], 4), silhouette=round(r["sil"], 4),
                         fit_s=r["fit_s"]))
        pd.DataFrame(rows).to_csv(csv, index=False)  # incremental
        log(f"exp1 N={n}: leaves={r['n_leaves']} kappa={r['kappa']:.3f} "
            f"sil={r['sil']:.3f} root={r['root_var']}@{r['root_thr']:.2f}")
        if n == 1000:
            keep = dict(grid=grid, Y_dtw=Y_dtw, dsum=dsum, res=r)
            a = grid.copy()
            a["leaf_id"] = r["leaf_ids"]
            a["analytical"] = analytical_label(grid)
            a["pred_leafmaj"] = r["pred"]
            a.to_csv(OUT / "assign_N1000_clean.csv", index=False)
    log(f"exp1 done -> {csv}")
    return keep


# ---------------------------------------------------------------- experiment 2
def exp2(keep):
    csv = OUT / "noise_sweep.csv"
    grid, Y_dtw, clean = keep["grid"], keep["Y_dtw"], keep["res"]
    sd = np.array([float(np.nanstd(Y_dtw[:, a, :])) for a in range(Y_dtw.shape[1])])
    log(f"exp2 signal SD per axis: {dict(zip(AXES, np.round(sd, 4)))}")
    rows = [dict(sigma=0.0, n_leaves=clean["n_leaves"], kappa=round(clean["kappa"], 4),
                 ari_vs_clean=1.0, root_var=clean["root_var"],
                 root_thr=round(clean["root_thr"], 4))]
    pd.DataFrame(rows).to_csv(csv, index=False)
    for k, sig in enumerate((0.05, 0.10, 0.20)):
        rng = np.random.default_rng(20260714 + k)
        noise = rng.normal(0.0, 1.0, Y_dtw.shape) * (sig * sd)[None, :, None]
        Yn = np.asarray(Y_dtw, dtype=np.float64) + noise
        t0 = time.time()
        dsum, _ = sdlib.compute_dtw(Yn, AXES, f"teacup_s{SEED}_N1000_noise{int(sig * 100):02d}")
        log(f"exp2 dtw sigma={sig}: {time.time() - t0:.0f}s")
        r = fit_and_score(grid, dsum)
        ari = float(adjusted_rand_score(clean["leaf_ids"], r["leaf_ids"]))
        rows.append(dict(sigma=sig, n_leaves=r["n_leaves"], kappa=round(r["kappa"], 4),
                         ari_vs_clean=round(ari, 4), root_var=r["root_var"],
                         root_thr=round(r["root_thr"], 4)))
        pd.DataFrame(rows).to_csv(csv, index=False)  # incremental
        log(f"exp2 sigma={sig}: leaves={r['n_leaves']} kappa={r['kappa']:.3f} ARI={ari:.3f}")
    log(f"exp2 done -> {csv}")


# ---------------------------------------------------------------- experiment 3
def exp3(keep):
    csv = OUT / "fuzzy_boundary.csv"
    grid, clean = keep["grid"], keep["res"]
    y = analytical_label(grid)
    margin = perp_margin(grid)
    pred_fixed = clean["pred"]  # unchanged seed-1 tree, clean leaf-majority mapping
    kappa_clean = float(cohen_kappa_score(y, pred_fixed))
    rows = []
    for s in (0.5, 1.0):
        p_flip = np.exp(-np.abs(margin) / s)
        kf, kr, fr = [], [], []
        for d in range(20):
            rng = np.random.default_rng(777000 + int(s * 10) * 1000 + d)
            flip = rng.random(len(y)) < p_flip
            yf = np.where(flip, 1 - y, y)
            kf.append(cohen_kappa_score(yf, pred_fixed))
            pr, _ = leaf_majority_pred(clean["leaf_ids"], yf)  # mapping refit on fuzzy labels
            kr.append(cohen_kappa_score(yf, pr))
            fr.append(float(flip.mean()))
        rows.append(dict(s=s, n_draws=20, kappa_clean=round(kappa_clean, 4),
                         kappa_fixedmap_mean=round(float(np.mean(kf)), 4),
                         kappa_fixedmap_sd=round(float(np.std(kf)), 4),
                         kappa_refitmap_mean=round(float(np.mean(kr)), 4),
                         kappa_refitmap_sd=round(float(np.std(kr)), 4),
                         flip_rate_mean=round(float(np.mean(fr)), 4)))
        pd.DataFrame(rows).to_csv(csv, index=False)  # incremental
        log(f"exp3 s={s}: kappa_fixed={rows[-1]['kappa_fixedmap_mean']:.3f} "
            f"kappa_refit={rows[-1]['kappa_refitmap_mean']:.3f} "
            f"flip_rate={rows[-1]['flip_rate_mean']:.3f}")
    log(f"exp3 done -> {csv}")


if __name__ == "__main__":
    log(f"start (OUT={OUT})")
    keep = exp1()
    exp2(keep)
    exp3(keep)
    (OUT / "DONE").write_text("ok\n")
    log("ALL DONE")
