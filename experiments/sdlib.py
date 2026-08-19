"""Experiment harness: wraps the paper's original_code/ pipelines with seed control + DTW caching.

Reuses the students' code via import (never modifies it):
- LHS sampling functions from the two Stage-1 scripts (exact rng semantics preserved)
- normalize_outputs / dtw_pairwise_multi_stage2 / per_sample_rules / medoid helpers from
  the Teacup Stage-2 script (identical in the W3 copy)
- TreeForecast from the W3 mt_tree.py copy (the .iloc positional-access variant, which is
  the pandas-3-safe one)
"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# Portable root: on the workstation this is the canonical path; on remote machines
# (e.g. tp) set SDTC_ROOT or rely on the fallback relative to this file.
ROOT = Path(os.environ.get(
    "SDTC_ROOT",
    Path(__file__).resolve().parent.parent
    if (Path(__file__).resolve().parent.parent / "original_code").exists()
    else "/media/baydogan/files/Research/SD/TugrulMelis/TreeClustering_Article_Final"))
KOD = ROOT / "original_code"
REV = ROOT / "experiments"
MODELS = ROOT / "vensim_models"
CACHE = REV / "cache"
RESULTS = REV / "results"
for d in (CACHE, RESULTS, CACHE / "models"):
    d.mkdir(parents=True, exist_ok=True)

# --- load the students' modules -------------------------------------------------
sys.path.insert(0, str(KOD / "Clustering_W3-main"))  # robust mt_tree copy wins
import mt_tree  # noqa: E402


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


stage2 = _load_module(KOD / "Clustering_Teacup-main" / "stage 2 std without run detection.py",
                      "stage2_teacup")
ts1 = _load_module(KOD / "Clustering_Teacup-main" / "teacup multi stage1.py", "teacup_stage1")
w3s1 = _load_module(KOD / "Clustering_W3-main" / "Stage1_world3.py", "w3_stage1")

# --- model translation (once, cached) -------------------------------------------
_MDL = {"teacup": MODELS / "temp_v2.mdl", "world3": MODELS / "wrld3-03.mdl",
        "invwf": REV / "e5_models" / "invwf_patched.mdl"}  # de-duplicated lookup point for pysd


def translated_model(case):
    """Translate the Vensim model once; cache the compiled .py under cache/models/."""
    import shutil
    import pysd
    py_out = CACHE / "models" / f"{case}.py"
    if not py_out.exists():
        model = pysd.read_vensim(str(_MDL[case]), encoding="utf-8")
        src = Path(model.py_model_file)  # pysd 3.x writes next to the .mdl
        shutil.copy2(src, py_out)
        model.doc.copy().to_csv(CACHE / "models" / f"{case}_doc.csv", index=False)
    return py_out


def name_resolver(case):
    import re
    translated_model(case)  # ensure the doc CSV exists
    doc = pd.read_csv(CACHE / "models" / f"{case}_doc.csv")
    canon = {}
    def c(s):
        return re.sub(r"[^a-z0-9]", "", str(s).lower())
    for _, r in doc.iterrows():
        canon[c(r["Real Name"])] = r["Py Name"]
        canon[c(r["Py Name"])] = r["Py Name"]
    return lambda name: canon[c(name)]

# --- parallel simulation ---------------------------------------------------------
_worker_model = None


def _init_worker(py_path):
    global _worker_model
    import pysd
    _worker_model = pysd.load(py_path)


def _sim_one(args):
    i, params, targets, times = args
    res = _worker_model.run(params=params, return_columns=targets,
                            return_timestamps=times, initial_condition="original",
                            progress=False)
    return i, np.stack([res[t].to_numpy() for t in targets]).astype(np.float32)


def simulate(case, grid, targets_py, times, dtw_factor=8, workers=None, log_every=100,
             checkpoint=None):
    """Run PySD in parallel over grid rows. Returns (Y_full, Y_dtw) as (N, A, T) arrays.

    Modest worker counts: the workstation runs other live experiments (user BO + R jobs).
    checkpoint: path stem for crash-safe partials; completed rows are flushed every
    log_every completions and reloaded on restart (resume skips finished rows).
    """
    py_path = str(translated_model(case))
    n = len(grid)
    A = len(targets_py)
    Y_full = np.zeros((n, A, len(times)), dtype=np.float32)
    done = np.zeros(n, dtype=bool)
    ck = Path(f"{checkpoint}_partial.npz") if checkpoint else None
    if ck and ck.exists():
        z = np.load(ck)
        Y_full, done = z["Y"], z["done"]
        print(f"[sim {case}] resume: {int(done.sum())}/{n} rows from checkpoint", flush=True)
    todo = [i for i in range(n) if not done[i]]
    tasks = [(i, grid.iloc[i].to_dict(), targets_py, times) for i in todo]
    workers = workers or int(os.environ.get("SDTC_WORKERS", "5"))
    t0 = time.time()
    import multiprocessing as mp
    if tasks:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(py_path,),
                                 mp_context=mp.get_context("fork")) as ex:
            futs = [ex.submit(_sim_one, t) for t in tasks]
            for k, fut in enumerate(as_completed(futs), 1):
                i, arr = fut.result()
                Y_full[i] = arr
                done[i] = True
                if k % log_every == 0:
                    print(f"[sim {case}] {int(done.sum())}/{n} ({time.time()-t0:.0f}s)",
                          flush=True)
                if ck and k % 25 == 0:
                    np.savez_compressed(ck, Y=Y_full, done=done)
    if ck:
        np.savez_compressed(ck, Y=Y_full, done=done)
    Y_dtw = Y_full[:, :, ::dtw_factor]
    return Y_full, Y_dtw

# --- case-specific sampling (exact reproduction of original semantics) ----------
TEACUP_BOUNDS_USER = {  # order matters for rng stream
    "Temperature Adjustment Delay": (1, 21, "float"),
    "Perception Delay": (1, 21, "float"),
}
W3_BOUNDS_USER = dict(w3s1.BOUNDS_USER)  # order preserved from their module
W3_YEAR_CHOICES = [1975, 1995, 2015, 2020]


def teacup_grid(seed, n=1000):
    resolve = name_resolver("teacup")
    bounds_py = {resolve(k): v for k, v in TEACUP_BOUNDS_USER.items()}
    return ts1.lhs_param_table(bounds_py, n=n, seed=seed)


def w3_grid(seed, n=1000, policy_mode="tied"):
    """policy_mode: 'tied' (paper: zpg=fce=policy_year) or 'decoupled' (all 4 independent)."""
    resolve = name_resolver("world3")
    bounds_py = {resolve(k): v for k, v in W3_BOUNDS_USER.items()}
    grid = w3s1.lhs(bounds_py, n, seed=seed)
    rng = np.random.default_rng(seed)
    p = {k: resolve(k) for k in ["policy_year", "zero_population_growth_time",
                                 "fertility_control_effectiveness_time",
                                 "land_life_policy_implementation_time"]}
    if policy_mode == "tied":
        grid[p["policy_year"]] = rng.choice(W3_YEAR_CHOICES, size=n, replace=True).astype(int)
        grid[p["zero_population_growth_time"]] = grid[p["policy_year"]]
        grid[p["fertility_control_effectiveness_time"]] = grid[p["policy_year"]]
        grid[p["land_life_policy_implementation_time"]] = rng.choice(
            W3_YEAR_CHOICES, size=n, replace=True).astype(int)
    elif policy_mode == "decoupled":
        for key in ["policy_year", "zero_population_growth_time",
                    "fertility_control_effectiveness_time",
                    "land_life_policy_implementation_time"]:
            grid[p[key]] = rng.choice(W3_YEAR_CHOICES, size=n, replace=True).astype(int)
    else:
        raise ValueError(policy_mode)
    return grid


CASE_CFG = {
    "teacup": dict(
        targets_user=["Actual Room Temperature", "Perceived Room Temperature"],
        axis_names=["ART", "PRT"],
        times=np.arange(0.0, 100.0 + 0.125, 0.125),
    ),
    "world3": dict(
        targets_user=["population", "industrial_output",
                      "industrial_output_per_capita", "persistent_pollution"],
        axis_names=["POP", "IO", "IOPC", "PPOL"],
        times=np.arange(1900.0, 2100.0 + 0.125, 0.125),
    ),
    # E5 third case: Sterman (2000) Ch.19 inventory-workforce model, Edalı (2022) setup:
    # 11 params at +/-50% of Saleh et al. (2010) defaults; 20% customer-order step at week 5.
    "invwf": dict(
        targets_user=["Inventory", "Labor"],
        axis_names=["INV", "LAB"],
        times=np.arange(0.0, 250.0 + 0.125, 0.125),
    ),
}

# Edalı 2022 Table 3 ranges (verbatim; order fixes the LHS rng stream)
INVWF_BOUNDS_USER = {
    "Average Duration of Employment": (50, 150),
    "Average Time to Fill Vacancies": (4, 12),
    "Inventory Adjustment Time": (6, 18),
    "Labor Adjustment Time": (9.5, 28.5),
    "Manufacturing Cycle Time": (4, 12),
    "Minimum Order Processing Time": (1, 3),
    "Productivity": (0.125, 0.375),
    "Safety Stock Coverage": (1, 3),
    "Standard Workweek": (20, 60),
    "Vacancy Adjustment Time": (2, 6),
    "WIP Adjustment Time": (3, 9),  # Edalı Table 3 calls it "WIP Inventory Adjustment Time"
}
INVWF_FIXED = {"Step Height": 0.2, "Step Time": 5.0}


def invwf_grid(seed, n=1000):
    resolve = name_resolver("invwf")
    bounds_py = {resolve(k): v for k, v in INVWF_BOUNDS_USER.items()}
    grid = w3s1.lhs(bounds_py, n, seed=seed)
    for k, v in INVWF_FIXED.items():
        grid[resolve(k)] = v
    return grid

# --- DTW (cached) -----------------------------------------------------------------


def compute_dtw(Y_dtw_raw, axis_names, cache_tag, norm_mode="standardize"):
    """Normalize (paper default: global per-axis z) then per-axis DTW, summed. Cached."""
    f = CACHE / f"{cache_tag}_dtw.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        axes = {n_: z[f"axis_{n_}"] for n_ in axis_names}
        return z["dsum"], axes
    Y = stage2.normalize_outputs(np.asarray(Y_dtw_raw, dtype=np.float64), norm_mode)
    labels = np.arange(Y.shape[0])
    dist_df, axis_dtws = stage2.dtw_pairwise_multi_stage2(
        Y, axis_names=axis_names, return_axis_dtws=True, row_norm="none", labels=labels)
    A = Y.shape[1]
    dsum = dist_df.values * A  # undo the /A average -> plain sum (paper Eq. 6)
    axes = {k: v.values for k, v in axis_dtws.items()}  # per-axis matrices are unscaled
    np.savez_compressed(f, dsum=dsum, **{f"axis_{k}": v for k, v in axes.items()})
    return dsum, axes

# --- tree fit + extraction ---------------------------------------------------------


def fit_tree(X, dsum, max_depth=4, min_leaf=30, obj_weights=(1.0, 0.1, 0.1)):
    dist_df = pd.DataFrame(dsum, index=X.index, columns=X.index)
    tree = mt_tree.TreeForecast(
        target_type="multi", max_features=None, max_target=1, max_depth=max_depth,
        min_samples_leaf=min_leaf, min_samples_split=min_leaf, split_style="custom",
        target_diff=False, lambda_decay=0.5, obj_weights=np.array(obj_weights), verbose=False)
    tree.fit(X, dist_df)
    leaf_ids = np.asarray(tree.apply(X, max_depth)).astype(int)
    names = stage2.make_cluster_names(leaf_ids)
    medoid_by_leaf, medoid_df = stage2.compute_cluster_medoids(dist_df, leaf_ids)
    return tree, leaf_ids, names, medoid_by_leaf, medoid_df


def leaf_rules(tree, X, max_depth):
    """One representative rule text per leaf (from the first member's root-leaf path)."""
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):  # printRule floods stdout
        rules_df, leaf_ids = stage2.per_sample_rules(tree, X, str(CACHE), max_depth, save=False)
    out = {}
    for lid in np.unique(leaf_ids):
        row = rules_df[rules_df["leaf_id"] == lid].iloc[0]
        out[int(lid)] = row["path_constraints"]
    return out, rules_df


def run_case(case, seed, n=1000, max_depth=4, min_leaf=30, policy_mode="tied",
             features_mode="paper", tag_extra=""):
    """Full pipeline for one (case, seed). Returns dict + writes results/{tag}/."""
    cfg = CASE_CFG[case]
    translated_model(case)
    resolve = name_resolver(case)
    tag = f"{case}_s{seed}" + (f"_{policy_mode}" if case == "world3" and policy_mode != "tied" else "") \
        + (f"_{features_mode}" if features_mode != "paper" else "") + tag_extra
    outd = RESULTS / tag
    outd.mkdir(parents=True, exist_ok=True)

    # 1) grid + simulate (cached)
    simf = CACHE / f"{case}_s{seed}_{policy_mode if case=='world3' else 'std'}_sim.npz"
    grid_csv = outd / "params.csv"
    if simf.exists() and grid_csv.exists():
        grid = pd.read_csv(grid_csv)
        Y_dtw = np.load(simf)["Y_dtw"]
    else:
        if case == "teacup":
            grid = teacup_grid(seed, n)
        elif case == "world3":
            grid = w3_grid(seed, n, policy_mode)
        else:
            grid = invwf_grid(seed, n)
        targets_py = [resolve(t) for t in cfg["targets_user"]]
        t0 = time.time()
        Y_full, Y_dtw = simulate(case, grid, targets_py, cfg["times"],
                                 checkpoint=str(simf).replace("_sim.npz", ""))
        print(f"[{tag}] simulated {n} runs in {time.time()-t0:.0f}s", flush=True)
        np.savez_compressed(simf, Y_dtw=Y_dtw)
        np.savez_compressed(CACHE / f"{case}_s{seed}_{policy_mode if case=='world3' else 'std'}_full.npz",
                            Y_full=Y_full[:, :, ::8])  # keep dt=1 full copy only (space)
        grid.to_csv(grid_csv, index=False)

    # 2) feature matrix
    X = grid.copy()
    if case == "invwf":  # fixed step-input params are not features
        drop = [c for c in X.columns
                if c in {name_resolver("invwf")(k) for k in INVWF_FIXED}]
        X = X.drop(columns=drop)
    if case == "world3" and features_mode == "merged":
        resolve = name_resolver("world3")
        zpg = resolve("zero_population_growth_time")
        fce = resolve("fertility_control_effectiveness_time")
        pol = resolve("policy_year")
        X = X.drop(columns=[zpg, fce]).rename(columns={pol: "policy_start_year"})

    # 3) DTW (cached) + tree
    dsum, _axes = compute_dtw(Y_dtw, cfg["axis_names"],
                              f"{case}_s{seed}_{policy_mode if case=='world3' else 'std'}")
    t0 = time.time()
    tree, leaf_ids, names, medoid_by_leaf, medoid_df = fit_tree(
        X, dsum, max_depth=max_depth, min_leaf=min_leaf)
    rules, rules_df = leaf_rules(tree, X, max_depth)
    print(f"[{tag}] tree fit in {time.time()-t0:.0f}s -> {len(np.unique(leaf_ids))} leaves",
          flush=True)

    # 4) persist
    assign = grid.copy()
    assign["leaf_id"] = leaf_ids
    assign["cluster"] = [names[int(l)] for l in leaf_ids]
    assign.to_csv(outd / "assignments.csv", index=False)
    medoid_df["cluster_name"] = medoid_df["leaf_id"].map(names)
    medoid_df.to_csv(outd / "medoids.csv", index=False)
    with open(outd / "rules.json", "w") as fjson:
        json.dump({names[k]: v for k, v in rules.items()}, fjson, indent=1)
    meta = dict(case=case, seed=seed, n=n, max_depth=max_depth, min_leaf=min_leaf,
                policy_mode=policy_mode, features_mode=features_mode,
                n_leaves=int(len(np.unique(leaf_ids))))
    with open(outd / "meta.json", "w") as fjson:
        json.dump(meta, fjson, indent=1)
    return dict(tag=tag, X=X, grid=grid, leaf_ids=leaf_ids, names=names, dsum=dsum,
                tree=tree, rules=rules, meta=meta)
