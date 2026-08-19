# -*- coding: utf-8 -*-
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mt_tree import TreeForecast
from numba import njit, prange
import shutil

@njit(cache=True)
def dtw_distance_1d_numba(a, b):
    a = a.ravel()
    b = b.ravel()
    n = a.shape[0]
    m = b.shape[0]
    INF = 1e18

    D = np.empty((n + 1, m + 1), dtype=np.float64)
    for i in range(n + 1):
        for j in range(m + 1):
            D[i, j] = INF
    D[0, 0] = 0.0

    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - b[j - 1])
            x = D[i - 1, j]
            y = D[i, j - 1]
            z = D[i - 1, j - 1]
            mn = x if x < y else y
            mn = mn if mn < z else z
            D[i, j] = cost + mn

    return D[n, m]

@njit(parallel=True, cache=True)
def dtw_pairwise_matrix_numba(Y):
    N = Y.shape[0]
    D = np.zeros((N, N), dtype=np.float64)
    for i in prange(N):
        D[i, i] = 0.0
        for j in range(i + 1, N):
            d = dtw_distance_1d_numba(Y[i], Y[j])
            D[i, j] = d
            D[j, i] = d
    return D


# ===================== USER CRITERIA CONFIG =====================
CRITERIA_TIME = 2100.0
CLUSTER_MIN_MATCH = 5
CLUSTER_MIN_FRAC = 0.30

USER_CRITERIA = [
    {"type": "expr", "expr": "pop_at_T > 3.46359e+09"}, ]
PATTERN_PARAMS = {
    "overshoot_flag": {
        "drop_frac_min": 0.15,
        "min_years_after_peak": 10.0,
        "window": "after_peak"
    },
    "collapse_flag": {
        "drop_frac_min": 0.70,
        "window": "full"
    },
}
# ===================== USER CONFIG ======================
PARAMS_CSV = r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\params.csv"

DF_TABLES_DTW = {
    "POPULATION":        r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\population_dtw_df.csv",
    "INDUSTRIAL_OUTPUT": r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\industrial_output_dtw_df.csv",
    "INDUSTRIAL_OUTPUT_PER_CAPITA": r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\industrial_output_per_capita_dtw_df.csv",
    "PERSISTENT_POLLUTION":    r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\persistent_pollution_dtw_df.csv",
}

DF_TABLES_FULL = {
    "POPULATION":        r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\population_full_df.csv",
    "INDUSTRIAL_OUTPUT": r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\industrial_output_full_df.csv",
    "INDUSTRIAL_OUTPUT_PER_CAPITA": r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\industrial_output_per_capita_full_df.csv",
    "PERSISTENT_POLLUTION":         r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\persistent_pollution_full_df.csv",
}

OUT_DIR  = r"C:\Users\ASUS\OneDrive\Desktop\W3 makale\world3_stage_1103_scenario_dt=0.125\world3_stage2_out_max_depth=4_1305"
# ===================== STAGE-1 FEATURE SET (SYNC) ======================
BOUNDS_USER = [
    "industrial_output_per_capita_desired",
    "average_life_of_industrial_capital_2",
    "average_life_of_land_normal",
    "industrial_material_emissions_factor",
    "desired_completed_family_size_normal",
    "technology_development_delay",
]

YEAR_CHOICES = [
    "policy_year",
    "fertility_control_effectiveness_time",
    "zero_population_growth_time",
    "land_life_policy_implementation_time",
]

FEATURES = BOUNDS_USER + YEAR_CHOICES
YEAR_FEATURES = YEAR_CHOICES

Y_NORM_MODE = "standardize"
TIME_START = 1900.0
TIME_STEP  = 1.0
SAVE_SPLITS_CSV = False
SAVE_PER_SAMPLE_RULES_CSV = False

# Comparison of two aggregation modes
DTW_AGG_MODES = ["sum"]

# =======================================================
# ============ GENERIC SAFE CALL HELPERS =================
def try_many_calls(obj, meth_name, positional_arg_candidates=(), kw_candidate_sets=()):
    meth = getattr(obj, meth_name, None)
    if meth is None:
        raise AttributeError(f"{meth_name} not found on {obj}")
    last_err = None
    if not positional_arg_candidates:
        positional_arg_candidates = [()]
    if not kw_candidate_sets:
        kw_candidate_sets = [dict()]
    for pos in positional_arg_candidates:
        for kw in kw_candidate_sets:
            try:
                return meth(*pos, **kw)
            except Exception as e:
                last_err = e
                continue
    raise last_err or RuntimeError(f"All {meth_name} call variants failed.")

# -------------------- DTW (1D) --------------------------
def _dtw_distance_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n, m = len(a), len(b)
    INF = 1e18
    D = np.full((n + 1, m + 1), INF, dtype=float)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])

def dtw_pairwise_1d(Y_2d: np.ndarray, labels=None) -> pd.DataFrame:
    Y = np.asarray(Y_2d, dtype=np.float64)
    D = dtw_pairwise_matrix_numba(Y)
    if labels is None:
        labels = np.arange(Y.shape[0])
    return pd.DataFrame(D, index=labels, columns=labels)

# -------------------- DTW (multivariate) ----------------
def normalize_outputs(Y_mv: np.ndarray, mode: str):
    if mode is None:
        return Y_mv
    Y = np.asarray(Y_mv, dtype=np.float64).copy()
    N, A, T = Y.shape

    if mode == 'standardize':
        for a in range(A):
            A2 = Y[:, a, :].astype(np.float64, copy=True)
            maxabs = np.nanmax(np.abs(A2))
            if np.isfinite(maxabs) and maxabs > 1e150:
                power = int(np.floor(np.log10(maxabs)) - 140)
                A2 = A2 / (10.0 ** power)
            mean = 0.0; M2 = 0.0; count = 0
            it = np.nditer(A2, flags=['multi_index'])
            while not it.finished:
                x = float(it[0])
                if np.isfinite(x):
                    count += 1
                    delta = x - mean
                    mean += delta / count
                    M2   += delta * (x - mean)
                it.iternext()
            std = np.sqrt(M2 / max(count,1)) if count > 1 else 1.0
            if not np.isfinite(std) or std == 0.0:
                std = 1.0
            Y[:, a, :] = (A2 - mean) / std
        return Y

    if mode == 'global':
        for a in range(A):
            axis_vals = Y[:, a, :]
            mn = float(np.nanmin(axis_vals)); mx = float(np.nanmax(axis_vals))
            span = mx - mn if mx > mn else 1.0
            Y[:, a, :] = (axis_vals - mn) / span
        return Y

    if mode == 'per_series':
        for n in range(N):
            for a in range(A):
                mn = float(np.nanmin(Y[n, a, :]))
                mx = float(np.nanmax(Y[n, a, :]))
                span = mx - mn if mx > mn else 1.0
                Y[n, a, :] = (Y[n, a, :] - mn) / span
        return Y

    raise ValueError("Unknown normalization mode")

def dtw_pairwise_multi_stage2(
    Y_mv: np.ndarray,
    axis_weights=None,
    axis_names=None,
    return_axis_dtws=False,
    row_norm: str = "none",
    labels=None
):
    Y_mv = np.asarray(Y_mv, dtype=float)
    if Y_mv.ndim != 3:
        raise ValueError("Y_mv must have shape (N, A, T)")
    N, A, T = Y_mv.shape
    w = np.ones(A, dtype=float) if axis_weights is None else np.asarray(axis_weights, dtype=float).reshape(-1)
    if w.size != A:
        raise ValueError("axis_weights length must match A")
    if axis_names is None:
        axis_names = [f"AXIS{a}" for a in range(A)]
    if labels is None:
        labels = np.arange(N)

    def _row_minmax_norm(Y2d):
        mn = Y2d.min(axis=1, keepdims=True)
        mx = Y2d.max(axis=1, keepdims=True)
        span = np.where((mx - mn) == 0.0, 1.0, (mx - mn))
        return (Y2d - mn) / span

    print(f"[info] MV-DTW: N={N}, A={A}, T={T}, weights={w.tolist()}, row_norm={row_norm}", flush=True)
    D_total = None
    axis_dtws = {}

    for a in range(A):
        Y_axis = Y_mv[:, a, :]
        Yn = _row_minmax_norm(Y_axis) if row_norm == "per_series" else Y_axis
        D_a = dtw_pairwise_1d(Yn, labels=labels)
        axis_dtws[str(axis_names[a]).upper()] = D_a
        D_total = (w[a] * D_a.values) if D_total is None else (D_total + w[a] * D_a.values)

    # Take the mean (not the sum) — distance comparable independent of the number of outputs
    df_total = pd.DataFrame(D_total / A, index=labels, columns=labels)
    return (df_total, axis_dtws) if return_axis_dtws else df_total

# ---------- Rule/constraint formatting --------------
def parse_constraints_from_path_text(path_text: str):
    bounds = {}
    if not isinstance(path_text, str) or not path_text.strip():
        return bounds
    s = path_text.replace("\\n", "\n")
    pat = re.compile(
        r"(?:Rule:\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*(<=|<|>=|>|≤|≥)\s*"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    )
    for m in pat.finditer(s):
        name, op, val = m.group(1), m.group(2), float(m.group(3))
        if op == "≤": op = "<="
        if op == "≥": op = ">="
        bd = bounds.get(name, {"low": -np.inf, "low_inc": False, "high": np.inf, "high_inc": False})
        if op in ("<", "<="):
            if (val < bd["high"]) or (val == bd["high"] and op == "<=" and not bd["high_inc"]):
                bd["high"] = val
                bd["high_inc"] = (op == "<=")
        else:
            if (val > bd["low"]) or (val == bd["low"] and op == ">=" and not bd["low_inc"]):
                bd["low"] = val
                bd["low_inc"] = (op == ">=")
        bounds[name] = bd
    return bounds

def format_constraints_compact(bounds: dict, max_items: int = 14) -> str:
    items = []
    for name, bd in bounds.items():
        lo     = bd.get("low", -np.inf)
        hi     = bd.get("high",  np.inf)
        lo_inc = bd.get("low_inc",  False)
        hi_inc = bd.get("high_inc", False)

        infeasible = False
        if np.isfinite(lo) and np.isfinite(hi):
            if lo > hi:
                infeasible = True
            if lo == hi and (not lo_inc or not hi_inc):
                infeasible = True

        if infeasible:
            s = f"{name}: INFEASIBLE (lo={lo:.6g}{'≤' if lo_inc else '<'} , hi={'≤' if hi_inc else '<'}{hi:.6g})"
        else:
            if np.isfinite(lo) and np.isfinite(hi):
                left  = "≤" if lo_inc else "<"
                right = "≤" if hi_inc else "<"
                s = f"{lo:.6g} {left} {name} {right} {hi:.6g}"
            elif np.isfinite(hi):
                sym = "≤" if hi_inc else "<"
                s = f"{name} {sym} {hi:.6g}"
            elif np.isfinite(lo):
                sym = "≥" if lo_inc else ">"
                s = f"{name} {sym} {lo:.6g}"
            else:
                s = f"{name}: (no bounds)"
        items.append(s)

    items.sort()
    if len(items) > max_items:
        items = items[:max_items] + ["…"]
    return "\n".join("• " + it for it in items)

# ================= RUN METRICS =================
def value_at_time(y, t, T):
    y = np.asarray(y)
    t = np.asarray(t)
    idx = np.where(np.isclose(t, T))[0]
    if len(idx):
        return float(y[idx[0]])
    if T < t.min() or T > t.max():
        return np.nan
    return float(np.interp(T, t, y))


def peak_stats(y, t):
    y = np.asarray(y)
    i = np.argmax(y)
    peak = y[i]
    t_peak = t[i]
    last = y[-1]
    drop = (peak - last) / peak if peak != 0 else np.nan
    return peak, t_peak, last, drop


def compute_run_metrics_world3(Y, t, axis_names, leaf_ids, cluster_names):
    name_to_idx = {n.upper(): i for i, n in enumerate(axis_names)}
    i_pop = name_to_idx["POPULATION"]
    i_ind = name_to_idx["INDUSTRIAL_OUTPUT"]
    i_indpc = name_to_idx["INDUSTRIAL_OUTPUT_PER_CAPITA"]
    i_pol = name_to_idx["PERSISTENT_POLLUTION"]

    rows = []
    for r in range(Y.shape[0]):
        pop = Y[r, i_pop]
        ind = Y[r, i_ind]
        indpc = Y[r, i_indpc]
        pol = Y[r, i_pol]

        pop_T = value_at_time(pop, t, CRITERIA_TIME)
        ind_T = value_at_time(ind, t, CRITERIA_TIME)
        indpc_T = value_at_time(indpc, t, CRITERIA_TIME)
        pol_T = value_at_time(pol, t, CRITERIA_TIME)

        pop_peak, pop_tpeak, pop_last, pop_drop = peak_stats(pop, t)
        ind_peak, ind_tpeak, ind_last, ind_drop = peak_stats(ind, t)
        indpc_peak, indpc_tpeak, indpc_last, indpc_drop = peak_stats(indpc, t)
        pol_peak, pol_tpeak, pol_last, pol_drop = peak_stats(pol, t)

        rows.append({
            "sample_id": r,
            "leaf_id": leaf_ids[r],
            "cluster": cluster_names.get(leaf_ids[r]),
            "pop_at_T": pop_T,
            "ind_at_T": ind_T,
            "indpc_at_T": indpc_T,
            "pol_at_T": pol_T,
            "pop_drop_frac": pop_drop,
            "ind_drop_frac": ind_drop,
            "indpc_drop_frac": indpc_drop,
            "pol_drop_frac": pol_drop,
        })

    return pd.DataFrame(rows)

def apply_user_criteria(df):
    masks = []
    for c in USER_CRITERIA:
        if c["type"] == "expr":
            m = df.eval(c["expr"])
            masks.append(m)
    if not masks:
        return pd.Series([True] * len(df), index=df.index)
    mask = masks[0]
    for m in masks[1:]:
        mask &= m
    return mask

# --------------- Output helpers --------------------
def print_and_save_splits(tree, X_cols, out_dir, save=True):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    if hasattr(tree, "splits"):
        pos_cands = [(), (getattr(tree, "Tree", None),), ([],)]
        kw_cands  = [dict(), dict(split_list=[])]
        for pos in pos_cands:
            try:
                s = try_many_calls(tree, "splits", [pos], kw_cands)
                if isinstance(s, (list, tuple)):
                    rows = [{"split": str(x)} for x in s]
                elif s is not None:
                    rows = [{"split": str(s)}]
                if rows:
                    break
            except Exception:
                continue
    if not rows:
        if hasattr(tree, "print_tree"):
            try:
                txt = str(tree.print_tree())
                lines = [ln for ln in txt.splitlines() if ln.strip()]
                rows = [{"split": line} for line in lines] or [{"split": "NA"}]
            except Exception:
                rows = [{"split": "NA"}]
        else:
            rows = [{"split": "NA"}]
    df = pd.DataFrame(rows)
    if save:
        df.to_csv(os.path.join(out_dir, "splits.csv"), index=False)
        print(f"[saved] splits.csv (rows: {len(df)})")
    return df

def per_sample_rules(tree, X_df: pd.DataFrame, out_dir: str, max_depth: int, save=True):
    os.makedirs(out_dir, exist_ok=True)
    n = len(X_df)
    leaf_ids = None
    for kw in [ {"depth":max_depth}, {"max_depth":max_depth}, {} ]:
        try:
            leaf_ids = np.asarray(tree.apply(X_df, **kw)).astype(int).reshape(-1)
            break
        except Exception:
            continue
    if leaf_ids is None:
        leaf_ids = np.empty(n, dtype=int)
        for i in range(n):
            ok = False
            for kw in [ {"depth":max_depth}, {"max_depth":max_depth}, {} ]:
                try:
                    leaf_ids[i] = int(tree.apply(X_df.iloc[[i]], **(kw)))
                    ok = True
                    break
                except Exception:
                    continue
            if not ok:
                leaf_ids[i] = -1
    raw_txt, merged_txt = [], []
    for i in range(n):
        txt = ""
        if hasattr(tree, "printRule"):
            variants = [
                dict(kwargs={"depth":max_depth, "node":getattr(tree,"Tree",None), "leaf_info_list":[]}),
                dict(kwargs={"max_depth":max_depth, "node":getattr(tree,"Tree",None), "leaf_info_list":[]}),
                dict(kwargs={"depth":max_depth}),
                dict(kwargs={"max_depth":max_depth}),
                dict(kwargs={}),
            ]
            for v in variants:
                try:
                    msgs = tree.printRule(X_df.iloc[[i]], **v["kwargs"])
                    txt = "\n".join([str(m) for m in msgs]) if isinstance(msgs, (list, tuple)) else str(msgs)
                    break
                except Exception:
                    continue
        raw_txt.append(txt)
        bounds = parse_constraints_from_path_text(txt)
        merged_txt.append(format_constraints_compact(bounds, max_items=24))
    df = pd.DataFrame({
        "sample_id": X_df.index,
        "leaf_id": leaf_ids,
        "path_text": raw_txt,
        "path_constraints": merged_txt
    })
    if save:
        df.to_csv(os.path.join(out_dir, "per_sample_rules.csv"), index=False)
        print("[saved] per_sample_rules.csv")
    return df, leaf_ids

# ========== Leaf → Cluster name ==========
def make_cluster_names(leaf_ids: np.ndarray) -> dict:
    lids = np.asarray(leaf_ids).astype(int)
    uniq = np.unique(lids)
    sizes = [(lid, int(np.sum(lids == lid))) for lid in uniq]
    sizes.sort(key=lambda x: -x[1])
    cluster_names = {}
    for rank, (lid, _) in enumerate(sizes, start=1):
        cluster_names[int(lid)] = f"C{rank}"
    return cluster_names

def compute_cluster_medoids(dist_df: pd.DataFrame, leaf_ids: np.ndarray):
    lids = np.asarray(leaf_ids).astype(int)
    sample_ids = np.asarray(dist_df.index)
    medoid_by_leaf = {}
    rows = []
    for lid in np.unique(lids):
        member_pos = np.where(lids == int(lid))[0]
        if member_pos.size == 0:
            continue
        member_ids = sample_ids[member_pos]
        subD = dist_df.loc[member_ids, member_ids].to_numpy(dtype=float)
        sums = subD.sum(axis=1)
        loc = int(np.argmin(sums))
        medoid_sample_id = member_ids[loc]
        medoid_by_leaf[int(lid)] = medoid_sample_id
        rows.append({
            "leaf_id": int(lid),
            "medoid_sample_id": int(medoid_sample_id),
            "cluster_size": int(member_pos.size),
            "within_cluster_distance_sum": float(sums[loc]),
        })
    return medoid_by_leaf, pd.DataFrame(rows)


def compute_global_ylim(Y, pad_ratio=0.05):
    arr = np.asarray(Y, dtype=float)
    y_min = float(np.nanmin(arr))
    y_max = float(np.nanmax(arr))
    if not np.isfinite(y_min) or not np.isfinite(y_max):
        return (0.0, 1.0)
    if y_min == y_max:
        pad = 1.0 if y_min == 0 else abs(y_min) * 0.05
        return (y_min - pad, y_max + pad)
    span = y_max - y_min
    pad = span * pad_ratio
    return (y_min - pad, y_max + pad)


def format_param_block(param_series: pd.Series, max_per_col: int = 8):
    items = [f"{k} = {float(v):.6g}" for k, v in param_series.items()]
    if not items:
        return "Medoid parameters\n(no parameters)", ""
    if len(items) <= max_per_col:
        left = "Medoid parameters\n" + "\n".join(items)
        right = ""
    else:
        mid = (len(items) + 1) // 2
        left = "Medoid parameters\n" + "\n".join(items[:mid])
        right = "\n".join(items[mid:])
    return left, right


def save_medoid_summary_csv(medoid_summary_df: pd.DataFrame, cluster_names: dict, out_path: str):
    df = medoid_summary_df.copy()
    if not df.empty:
        df["cluster_name"] = df["leaf_id"].map(cluster_names)
    df.to_csv(out_path, index=False)
    print(f"[saved] {out_path}")


def plot_per_leaf_series_4x1_world3(
    Y_population, Y_industrial, Y_industrial_pc, Y_pollution,
    t, leaf_ids, rules_df, out_dir,
    normalize_series=True,
    pop_label="POP",
    ind_label="IO",
    indpc_label="IOPC",
    pol_label="PPOL",
    title_fontsize=44,        # was 22 → 2x
    line_width=2.8,
    text_fontsize=36,         # was 18 → 2x
    show_mean=False,
    show_median=False,
    per_series_alpha=0.35,
    per_series_lw=1.2,
    max_rules_items=24,
    cluster_names=None,
    fixed_ylims: dict | None = None,
    medoid_by_leaf: dict | None = None,
    X_df: pd.DataFrame | None = None,
    sample_ids=None,
    file_suffix: str = "real",
):
    import matplotlib.patheffects

    outp = os.path.join(out_dir, "leaf_plots")
    os.makedirs(outp, exist_ok=True)

    def minmax_norm_rows(A):
        A = np.asarray(A, dtype=float)
        mn = A.min(axis=1, keepdims=True)
        mx = A.max(axis=1, keepdims=True)
        span = np.where((mx - mn) == 0.0, 1.0, (mx - mn))
        return (A - mn) / span

    def _merge_all_from_texts(texts):
        merged = {}
        for s in (texts or []):
            for name, b in parse_constraints_from_path_text(str(s)).items():
                cur = merged.get(name, {"low": -np.inf, "low_inc": False, "high": np.inf, "high_inc": False})
                if (b["low"] > cur["low"]) or (b["low"] == cur["low"] and b["low_inc"] and not cur["low_inc"]):
                    cur["low"], cur["low_inc"] = b["low"], b["low_inc"]
                if (b["high"] < cur["high"]) or (b["high"] == cur["high"] and b["high_inc"] and not cur["high_inc"]):
                    cur["high"], cur["high_inc"] = b["high"], b["high_inc"]
                merged[name] = cur
        return merged

    Yp = minmax_norm_rows(Y_population) if normalize_series else np.asarray(Y_population, dtype=float)
    Yi = minmax_norm_rows(Y_industrial) if normalize_series else np.asarray(Y_industrial, dtype=float)
    Yipc = minmax_norm_rows(Y_industrial_pc) if normalize_series else np.asarray(Y_industrial_pc, dtype=float)
    Yl = minmax_norm_rows(Y_pollution) if normalize_series else np.asarray(Y_pollution, dtype=float)

    leaf_ids_arr = np.asarray(leaf_ids).astype(int)
    lids = np.unique(leaf_ids_arr)
    sample_ids_arr = np.asarray(sample_ids) if sample_ids is not None else None

    leaf_to_rules = {}
    if rules_df is not None and {"leaf_id", "path_text"} <= set(rules_df.columns):
        tmp = rules_df.copy()
        tmp["leaf_id"] = tmp["leaf_id"].astype(int)
        for lid in lids:
            pt = tmp[tmp["leaf_id"] == int(lid)]["path_text"].astype(str).tolist()
            merged = _merge_all_from_texts(pt)
            leaf_to_rules[int(lid)] = format_constraints_compact(merged, max_items=max_rules_items)

    for lid in lids:
        idxs = np.where(leaf_ids_arr == int(lid))[0]
        if idxs.size == 0:
            continue

        medoid_sample_id = None
        medoid_pos = None
        if medoid_by_leaf is not None and sample_ids_arr is not None:
            medoid_sample_id = medoid_by_leaf.get(int(lid), None)
            if medoid_sample_id is not None:
                found = np.where(sample_ids_arr == medoid_sample_id)[0]
                if found.size > 0:
                    medoid_pos = int(found[0])

        # 4 panels: plots only (rules panel removed)
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(
            4, 1,
            figsize=(24, 28),
            constrained_layout=True
        )

        cname = cluster_names.get(int(lid), f"leaf {int(lid)}") if cluster_names else f"leaf {int(lid)}"
        pe = [matplotlib.patheffects.withStroke(linewidth=line_width + 4.0, foreground="white")]

        # Fonts enlarged 2x (original: 20, 16, 14)
        axis_label_fontsize = 35
        tick_fontsize = 28
        legend_fontsize = 32

        # --- Population ---
        Y_leaf = Yp[idxs]
        ax1.plot(t, Y_leaf.T, linewidth=per_series_lw, alpha=per_series_alpha)
        if medoid_pos is not None:
            ax1.plot(t, Yp[medoid_pos],
                linewidth=line_width + 1.4, color="crimson", alpha=1.0,
                zorder=5, solid_capstyle="round", path_effects=pe, label="medoid"
            )
            ax1.legend(fontsize=legend_fontsize, loc="upper right", framealpha=0.85)
        elif show_mean:
            ax1.plot(t, Y_leaf.mean(axis=0), linewidth=line_width, alpha=0.98)
        if show_median:
            ax1.plot(t, np.median(Y_leaf, axis=0), linewidth=line_width * 0.9, linestyle="--", alpha=0.85)
        ax1.set_ylabel(pop_label, fontsize=axis_label_fontsize)
        ax1.set_title(f"{cname} (leaf {int(lid)}) — size={len(idxs)}", fontsize=title_fontsize, pad=12)

        # --- Industrial Output ---
        Y_leaf = Yi[idxs]
        ax2.plot(t, Y_leaf.T, linewidth=per_series_lw, alpha=per_series_alpha)
        if medoid_pos is not None:
            ax2.plot(t, Yi[medoid_pos],
                linewidth=line_width + 1.4, color="crimson", alpha=1.0,
                zorder=5, solid_capstyle="round", path_effects=pe
            )
        elif show_mean:
            ax2.plot(t, Y_leaf.mean(axis=0), linewidth=line_width, alpha=0.98)
        if show_median:
            ax2.plot(t, np.median(Y_leaf, axis=0), linewidth=line_width * 0.9, linestyle="--", alpha=0.85)
        ax2.set_ylabel(ind_label, fontsize=axis_label_fontsize)

        # --- Industrial Output Per Capita ---
        Y_leaf = Yipc[idxs]
        ax3.plot(t, Y_leaf.T, linewidth=per_series_lw, alpha=per_series_alpha)
        if medoid_pos is not None:
            ax3.plot(t, Yipc[medoid_pos],
                linewidth=line_width + 1.4, color="crimson", alpha=1.0,
                zorder=5, solid_capstyle="round", path_effects=pe
            )
        elif show_mean:
            ax3.plot(t, Y_leaf.mean(axis=0), linewidth=line_width, alpha=0.98)
        if show_median:
            ax3.plot(t, np.median(Y_leaf, axis=0), linewidth=line_width * 0.9, linestyle="--", alpha=0.85)
        ax3.set_ylabel(indpc_label, fontsize=axis_label_fontsize)

        # --- Persistent Pollution ---
        Y_leaf = Yl[idxs]
        ax4.plot(t, Y_leaf.T, linewidth=per_series_lw, alpha=per_series_alpha)
        if medoid_pos is not None:
            ax4.plot(t, Yl[medoid_pos],
                linewidth=line_width + 1.4, color="crimson", alpha=1.0,
                zorder=5, solid_capstyle="round", path_effects=pe
            )
        elif show_mean:
            ax4.plot(t, Y_leaf.mean(axis=0), linewidth=line_width, alpha=0.98)
        if show_median:
            ax4.plot(t, np.median(Y_leaf, axis=0), linewidth=line_width * 0.9, linestyle="--", alpha=0.85)
        ax4.set_ylabel(pol_label, fontsize=axis_label_fontsize)
        ax4.set_xlabel("Time", fontsize=axis_label_fontsize)

        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
            ax.tick_params(axis="both", labelsize=tick_fontsize)

            # Enlarges the offset text at the top (e.g. 1e10):
            ax.yaxis.get_offset_text().set_fontsize(tick_fontsize)

            ax.set_xlim(float(t[0]), float(t[-1]))
            ax.margins(x=0)

        if fixed_ylims is not None:
            if "pop" in fixed_ylims:
                ax1.set_ylim(*fixed_ylims["pop"])
            if "ind" in fixed_ylims:
                ax2.set_ylim(*fixed_ylims["ind"])
            if "indpc" in fixed_ylims:
                ax3.set_ylim(*fixed_ylims["indpc"])
            if "pol" in fixed_ylims:
                ax4.set_ylim(*fixed_ylims["pol"])

        if not normalize_series:
            for ax in (ax1, ax2, ax3, ax4):
                ymin, ymax = ax.get_ylim()
                if np.isfinite(ymin) and ymin >= 0:
                    ax.set_ylim(bottom=0.0)
                ax.margins(y=0)



        fpath = os.path.join(outp, f"leaf_{int(lid)}_WORLD3_4x1_{file_suffix}.png")
        fig.savefig(fpath, dpi=220)
        plt.close(fig)
        print(f"[saved] {fpath}")


def plot_cluster_medoids_4x1_world3(
    Y_population, Y_industrial, Y_industrial_pc, Y_pollution,
    t, leaf_ids, out_dir,
    medoid_by_leaf,
    X_df=None,
    cluster_names=None,
    sample_ids=None,
    pop_label="Population",
    ind_label="Industrial Output",
    indpc_label="Industrial Output Per Capita",
    pol_label="Persistent Pollution",
    title_fontsize=32,       # was 16 → 2x
    line_width=2.3,
    text_fontsize=28,        # was 14 → 2x
    fixed_ylims: dict | None = None,
    file_suffix: str = "real",
):
    outp = os.path.join(out_dir, "medoid_plots")
    os.makedirs(outp, exist_ok=True)

    Yp = np.asarray(Y_population, dtype=float)
    Yi = np.asarray(Y_industrial, dtype=float)
    Yipc = np.asarray(Y_industrial_pc, dtype=float)
    Yl = np.asarray(Y_pollution, dtype=float)

    sample_ids_arr = np.asarray(sample_ids) if sample_ids is not None else None
    lids = np.unique(np.asarray(leaf_ids).astype(int))

    # Fonts 2x (original: ylabel 17, xlabel 17, tick 14)
    axis_label_fontsize = 34
    tick_fontsize = 28

    for lid in lids:
        medoid_sample_id = medoid_by_leaf.get(int(lid), None)
        if medoid_sample_id is None or sample_ids_arr is None:
            continue

        found = np.where(sample_ids_arr == medoid_sample_id)[0]
        if found.size == 0:
            continue
        medoid_pos = int(found[0])

        # 4 panels only (param panel removed)
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(
            4, 1,
            figsize=(22, 22),
            constrained_layout=True
        )

        cname = cluster_names.get(int(lid), f"leaf {int(lid)}") if cluster_names else f"leaf {int(lid)}"

        ax1.plot(t, Yp[medoid_pos], linewidth=line_width)
        ax2.plot(t, Yi[medoid_pos], linewidth=line_width)
        ax3.plot(t, Yipc[medoid_pos], linewidth=line_width)
        ax4.plot(t, Yl[medoid_pos], linewidth=line_width)

        ax1.set_title(f"{cname} (leaf {int(lid)}) — medoid sample={medoid_sample_id}", fontsize=title_fontsize, pad=12)
        ax1.set_ylabel(pop_label, fontsize=axis_label_fontsize)
        ax2.set_ylabel(ind_label, fontsize=axis_label_fontsize)
        ax3.set_ylabel(indpc_label, fontsize=axis_label_fontsize)
        ax4.set_ylabel(pol_label, fontsize=axis_label_fontsize)
        ax4.set_xlabel("Time", fontsize=axis_label_fontsize)

        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            ax.set_xlim(float(t[0]), float(t[-1]))
            ax.margins(x=0)

        if fixed_ylims is not None:
            if "pop" in fixed_ylims:
                ax1.set_ylim(*fixed_ylims["pop"])
            if "ind" in fixed_ylims:
                ax2.set_ylim(*fixed_ylims["ind"])
            if "indpc" in fixed_ylims:
                ax3.set_ylim(*fixed_ylims["indpc"])
            if "pol" in fixed_ylims:
                ax4.set_ylim(*fixed_ylims["pol"])

        for ax in (ax1, ax2, ax3, ax4):
            ymin, ymax = ax.get_ylim()
            if np.isfinite(ymin) and ymin >= 0:
                ax.set_ylim(bottom=0.0)
            ax.margins(y=0)

        fpath = os.path.join(outp, f"leaf_{int(lid)}_WORLD3_medoid_{file_suffix}.png")
        fig.savefig(fpath, dpi=220)
        plt.close(fig)
        print(f"[saved] {fpath}")



def plot_pcp_per_cluster_global_feature_axes(
    X_df: pd.DataFrame,
    leaf_ids: np.ndarray,
    cluster_names: dict,
    out_dir: str,
    subdir: str = "pcp_by_cluster",
    figsize=(20, 12),         # was (12, 7)
    lw_minmax: float = 2.8,
    alpha_minmax: float = 0.95,
    alpha_fill: float = 0.12,
    pad_frac: float = 0.0,
    max_clusters: int | None = None,
):
    base_out = os.path.join(out_dir, subdir)
    os.makedirs(base_out, exist_ok=True)

    cols = X_df.columns.tolist()
    YEAR_SET = set(YEAR_FEATURES)

    X_all = X_df[cols].to_numpy(dtype=float)
    xs = np.arange(len(cols))

    feat_min = np.nanmin(X_all, axis=0).astype(float)
    feat_max = np.nanmax(X_all, axis=0).astype(float)

    feat_min2 = feat_min.copy()
    feat_max2 = feat_max.copy()
    for j in range(len(cols)):
        mn, mx = float(feat_min2[j]), float(feat_max2[j])
        if (not np.isfinite(mn)) or (not np.isfinite(mx)) or mx == mn:
            dv = 1.0 if (not np.isfinite(mn) or mn == 0.0) else abs(mn) * 0.1
            mn = (0.0 if not np.isfinite(mn) else mn) - dv
            mx = (0.0 if not np.isfinite(mx) else mx) + dv
        p = (mx - mn) * pad_frac
        feat_min2[j] = mn - p
        feat_max2[j] = mx + p

    def ycoord(j, v):
        mn = float(feat_min2[j]); mx = float(feat_max2[j])
        sp = (mx - mn) if mx > mn else 1.0
        return (v - mn) / sp

    labels = np.array([cluster_names.get(int(l), f"C{int(l)}") for l in leaf_ids])
    uniq = np.unique(labels)

    sizes = {cl: int(np.sum(labels == cl)) for cl in uniq}
    uniq_sorted = sorted(uniq, key=lambda cl: -sizes[cl])
    if max_clusters is not None:
        uniq_sorted = uniq_sorted[:int(max_clusters)]

    cmap = plt.cm.tab10
    color_map = {cl: cmap(i % 10) for i, cl in enumerate(uniq_sorted)}

    for cl in uniq_sorted:
        idxs = np.where(labels == cl)[0]
        if idxs.size == 0:
            continue

        Xc = X_all[idxs, :]
        vmin = np.nanmin(Xc, axis=0)
        vmax = np.nanmax(Xc, axis=0)

        ymin_line = np.array([ycoord(j, vmin[j]) for j in range(len(cols))])
        ymax_line = np.array([ycoord(j, vmax[j]) for j in range(len(cols))])

        fig, ax = plt.subplots(figsize=figsize)

        for i, col in enumerate(cols):
            ax.axvline(i, color="black", linewidth=1.6, zorder=3)

            raw_lo, raw_hi = float(feat_min2[i]), float(feat_max2[i])

            if col in YEAR_SET:
                lo_i = int(np.floor(raw_lo))
                hi_i = int(np.ceil(raw_hi))
                tick_vals = np.linspace(lo_i, hi_i, 6)
                tick_vals = [int(round(x)) for x in tick_vals]
                tick_vals = sorted(list(dict.fromkeys(tick_vals)))
            else:
                tick_vals = np.linspace(raw_lo, raw_hi, 6)

            for tv in tick_vals:
                y = ycoord(i, float(tv))
                ax.plot([i - 0.04, i], [y, y], color="black", linewidth=1.0, zorder=4)
                lab = f"{int(tv)}" if col in YEAR_SET else f"{float(tv):.3g}"
                ax.text(i - 0.06, y, lab, ha="right", va="center", fontsize=18)  # was 9 → 2x

        colr = color_map[cl]

        ax.fill_between(xs, ymin_line, ymax_line, color=colr, alpha=alpha_fill, zorder=1)
        ax.plot(xs, ymin_line, color=colr, linewidth=lw_minmax, alpha=alpha_minmax, zorder=2)
        ax.plot(xs, ymax_line, color=colr, linewidth=lw_minmax, alpha=alpha_minmax, zorder=2)

        pretty_cols = [c.replace("_", "\n") for c in cols]
        ax.set_xticks(xs)
        ax.set_xticklabels(pretty_cols, fontsize=18)  # was 9 → 2x

        ax.set_xlim(-0.4, len(cols) - 0.6)
        ax.set_ylim(-0.05, 1.05)
        ax.get_yaxis().set_visible(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_title(f"PCP- Class ID : {cl}- (n={sizes[cl]})", fontsize=28, fontweight="bold", pad=18)  # was 14 → 2x

        leg = ax.legend(
            handles=[
                Line2D([0], [0], color=colr, lw=3, label=f"{cl} (n={sizes[cl]})"),
                Line2D([0], [0], color=colr, lw=6, alpha=0.25, label="cluster min/max envelope"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.12),
            ncol=2, frameon=True, fontsize=20  # was 10 → 2x
        )
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_alpha(0.95)
        leg.get_frame().set_edgecolor("black")

        plt.tight_layout()
        path = os.path.join(base_out, f"pcp_{cl}_global_feature_axes.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[saved] {path}")


# -------- Numberline / Feature distribution ----------
def plot_numberlines_from_df(
    X: pd.DataFrame,
    out_path: str,
    max_params: int = 8,
    layout_cols: int = 2,
    dpi: int = 240,
    pad_frac: float = 0.05,
    show_iqr: bool = True,
):
    import math
    rng = np.random.default_rng(42)
    cols = list(X.columns[:max_params]) if max_params else list(X.columns)
    n = len(cols)
    rows = math.ceil(n / layout_cols) if layout_cols else 1
    mins = X[cols].min(axis=0).astype(float)
    maxs = X[cols].max(axis=0).astype(float)
    for c in cols:
        if mins[c] == maxs[c]:
            dv = 1.0 if mins[c] == 0 else abs(mins[c]) * 0.1
            mins[c] -= dv; maxs[c] += dv
        span = maxs[c] - mins[c]
        mins[c] -= span * 0.05
        maxs[c] += span * 0.05
    fig, axes = plt.subplots(rows, layout_cols, figsize=(10, 2.4*rows + 1.4), constrained_layout=True)
    axes = np.array(axes).flatten() if isinstance(axes, np.ndarray) else np.array([axes])
    for k, c in enumerate(cols):
        ax = axes[k]
        v = X[c].astype(float).to_numpy()
        lo, hi = float(mins[c]), float(maxs[c])
        for sp in ("left", "right", "top", "bottom"):
            ax.spines[sp].set_visible(True)
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.set_visible(False)
        ax.grid(True, axis="x", alpha=0.25, linestyle="--", linewidth=0.6)
        ax.hlines(0, lo, hi, linewidth=2)
        if show_iqr and v.size:
            q1, q3 = np.quantile(v, [0.25, 0.75])
            ax.axvspan(q1, q3, ymin=0.36, ymax=0.64, alpha=0.22)
        if v.size:
            med = float(np.median(v))
            ax.vlines(med, -0.22, 0.22, linewidth=1.6)
        if v.size:
            jitter = (rng.random(len(v)) - 0.5) * 0.16
            ax.scatter(v, jitter, s=18, alpha=0.9, edgecolors="none")
            meanv = float(np.mean(v))
            ax.plot([meanv], [0], marker="o", markersize=7)
        ax.text(lo, -0.46, f"{lo:.4g}", ha="left",  va="top", fontsize=8)
        ax.text(hi, -0.46, f"{hi:.4g}", ha="right", va="top", fontsize=8)
        ax.set_xlabel(str(c), fontsize=10)
        ax.set_ylim(-0.6, 0.6)
        ax.set_xlim(lo, hi)
        ax.add_patch(plt.Rectangle((lo, -0.5),  hi-lo, 1.0, fill=False, linewidth=0.8, alpha=0.9))
    for r in range(n, rows*layout_cols):
        axes[r].axis("off")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[saved] {out_path}")

def plot_numberlines_by_cluster(X, leaf_ids, out_dir, max_params=8, layout_cols=2):
    outp = os.path.join(out_dir, "numberlines_by_cluster")
    os.makedirs(outp, exist_ok=True)
    unique_leaves = np.unique(leaf_ids)
    for rank, lid in enumerate(unique_leaves, start=1):
        idxs = np.where(leaf_ids == lid)[0]
        if idxs.size == 0:
            continue
        X_sub = X.iloc[idxs].copy()
        out_path = os.path.join(outp, f"leaf_{int(lid)}_C{rank}_numberlines.png")
        plot_numberlines_from_df(X_sub, out_path, max_params=max_params, layout_cols=layout_cols)

# ================== RULES LOG ==================
def log_rules_table_to_txt(rules_df, leaf_ids, cluster_names, X_df, out_path):

    lids_arr = np.asarray(leaf_ids).astype(int)
    sizes = sorted(
        [(lid, int(np.sum(lids_arr == lid))) for lid in np.unique(lids_arr)],
        key=lambda x: -x[1]
    )
    sep  = "=" * 60
    thin = "-" * 60

    lines = [
        sep,
        "CLUSTER RULES LOG",
        sep,
        f"Total clusters : {len(sizes)}",
        f"Total samples  : {len(lids_arr)}",
        sep,
    ]

    for lid, sz in sizes:
        cname = cluster_names.get(int(lid), f"leaf{lid}")
        idxs  = np.where(lids_arr == int(lid))[0]

        lines += ["", f"{cname}  (leaf_id={lid}, n={sz})", thin]

        # Merge all path_text bounds for this leaf — same logic as plot_per_leaf_series_4x1_world3
        all_bounds = {}
        if rules_df is not None and {"leaf_id", "path_text"} <= set(rules_df.columns):
            tmp = rules_df[rules_df["leaf_id"].astype(int) == int(lid)]
            for txt in tmp["path_text"].astype(str):
                for name, bd in parse_constraints_from_path_text(txt).items():
                    cur = all_bounds.get(name, {
                        "low": -np.inf, "low_inc": False,
                        "high":  np.inf, "high_inc": False
                    })
                    if bd["low"] > cur["low"] or (bd["low"] == cur["low"] and bd["low_inc"] and not cur["low_inc"]):
                        cur["low"], cur["low_inc"] = bd["low"], bd["low_inc"]
                    if bd["high"] < cur["high"] or (bd["high"] == cur["high"] and bd["high_inc"] and not cur["high_inc"]):
                        cur["high"], cur["high_inc"] = bd["high"], bd["high_inc"]
                    all_bounds[name] = cur

        # Render exactly as format_constraints_compact does (same bullet style)
        rules_block = format_constraints_compact(all_bounds, max_items=999)
        lines.append("Rules")
        if rules_block.strip():
            lines += rules_block.splitlines()
        else:
            lines.append("(no rules)")

        # Parameter stats block
        lines += ["", "Parameters  (min / median / max)"]
        if X_df is not None and len(idxs) > 0:
            X_sub = X_df.iloc[idxs]
            col_w = max(len(str(c)) for c in X_sub.columns) + 2
            for col in X_sub.columns:
                v = X_sub[col].astype(float)
                lines.append(
                    f"  {str(col):<{col_w}}  {v.min():.6g}  /  "
                    f"{float(np.median(v)):.6g}  /  {v.max():.6g}"
                )
        else:
            lines.append("  (not available)")

        lines.append(sep)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[saved] {out_path}")


# ================== EXCEL LOGGING ==================
def log_dtw_reorder_to_excel(dist_df, leaf_ids, rules_df=None, out_path="dtw_reordered_log.xlsx"):
    uniq = np.unique(leaf_ids)
    clusters_raw = [list(np.where(leaf_ids == lid)[0]) for lid in uniq]
    sizes = [len(c) for c in clusters_raw]
    order = np.argsort([-s for s in sizes])
    ordered_clusters = [sorted(clusters_raw[i]) for i in order]
    ordered_labels = [dist_df.index[s] for cl in ordered_clusters for s in cl]
    D = dist_df.loc[ordered_labels, ordered_labels]

    engine = "xlsxwriter"
    try:
        import xlsxwriter  # noqa: F401
    except Exception:
        engine = "openpyxl"

    with pd.ExcelWriter(out_path, engine=engine) as writer:
        rows = [{"cluster_id": f"C{k}", "size": len(cl),
                 "members": ",".join(map(lambda z: str(dist_df.index[z]), cl))}
                for k, cl in enumerate(ordered_clusters, start=1)]
        pd.DataFrame(rows).to_excel(writer, index=False, sheet_name="clusters")

        def _intra_mean(df, idxs):
            if len(idxs) <= 1:
                return 0.0
            sub = df.values[np.ix_(idxs, idxs)]
            triu = sub[np.triu_indices_from(sub, k=1)]
            return float(np.mean(triu)) if triu.size else 0.0
        rows2 = [{"cluster_id": f"C{k}", "size": len(cl), "intra_mean": _intra_mean(dist_df, cl)}
                 for k, cl in enumerate(ordered_clusters, start=1)]
        pd.DataFrame(rows2).to_excel(writer, index=False, sheet_name="cluster_stats")

        smp = pd.DataFrame({"sample_id": dist_df.index, "leaf_id": leaf_ids})
        if rules_df is not None:
            rule_txt = None
            if "path_constraints" in rules_df.columns:
                rule_txt = rules_df["path_constraints"].astype(str)
            elif "path_text" in rules_df.columns:
                rule_txt = rules_df["path_text"].astype(str).map(
                    lambda s: format_constraints_compact(parse_constraints_from_path_text(s), max_items=999)
                )
            if rule_txt is not None:
                smp = smp.merge(pd.DataFrame({"sample_id": rules_df["sample_id"], "rule_short": rule_txt}),
                                on="sample_id", how="left")
        smp.to_excel(writer, index=False, sheet_name="samples")

        pd.DataFrame({"ordered_labels": ordered_labels}).to_excel(writer, index=False, sheet_name="order")

        D_rounded = D.round(2)
        D_rounded.to_excel(writer, sheet_name="dtw_reordered", index=True)

        if engine == "xlsxwriter":
            wb, ws = writer.book, writer.sheets["dtw_reordered"]
            n = D.shape[0]
            start_row, start_col = 1, 1
            end_row, end_col = start_row + n - 1, start_col + n - 1
            ws.conditional_format(start_row, start_col, end_row, end_col, {
                "type": "3_color_scale",
                "min_color": "#1f3b4d",
                "mid_color": "#2f8fab",
                "max_color": "#f1e05a",
            })
            border_fmt = wb.add_format({"top": 2, "bottom": 2, "left": 2, "right": 2})
            cur = 0
            for cl in ordered_clusters:
                size = len(cl)
                r0 = start_row + cur
                c0 = start_col + cur
                r1 = r0 + size - 1
                c1 = c0 + size - 1
                ws.conditional_format(r0, c0, r1, c1, {"type": "no_errors", "format": border_fmt})
                cur += size
            numfmt = wb.add_format({"num_format": "0.00"})
            ws.set_column(0, 0, 12)
            ws.set_column(start_col, end_col, 6, numfmt)
    print(f"[saved] {out_path}")
    return ordered_labels, ordered_clusters, D

# --------------- UNIVERSAL READER + LOADER ---------------
def _drop_indexish(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [c for c in df.columns if str(c).lower().startswith("unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df

def _read_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    elif ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported extension: {ext} ({path})")
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected a table format: {path}")
    return _drop_indexish(df)

def _extract_timeseries_matrix(dfo: pd.DataFrame, n_expected: int):
    df = dfo.copy()
    idx_like = []
    for c in list(df.columns):
        lc = str(c).strip().lower()
        if lc in ("run", "sample_id", "id", "index"):
            idx_like.append(c)
    if idx_like:
        c0 = idx_like[0]
        vals = df[c0].values
        try:
            if len(np.unique(vals)) == len(vals):
                df = df.set_index(c0, drop=True)
        except Exception:
            pass
        df = df.drop(columns=idx_like, errors="ignore")

    floatable = []
    for c in df.columns:
        try:
            float(c)
            floatable.append(c)
        except Exception:
            continue

    if floatable:
        t = np.array([float(c) for c in floatable], dtype=float)
        df = df[floatable].copy()
        df.columns = t
    else:
        T = df.shape[1]
        t = TIME_START + np.arange(T, dtype=float) * TIME_STEP
        df.columns = t

    if df.shape[0] != n_expected:
        raise ValueError(f"Row count mismatch: params N={n_expected}, table N={df.shape[0]}")

    if len(t) >= 3:
        dts = np.unique(np.round(np.diff(t), 9))
        if len(dts) != 1 or not np.isclose(dts[0], TIME_STEP):
            print(f"[warn] Time step in file is {dts} (file timestamps will be used in plots).")

    return df.to_numpy(dtype=float), t

def load_from_tables(params_csv: str, features, df_paths: dict):
    dfp = pd.read_csv(params_csv)
    dfp = _drop_indexish(dfp)

    if features is None:
        num = dfp.select_dtypes(include=[np.number]).columns.tolist()
        if not num:
            raise ValueError("No numeric columns in params.csv; specify FEATURES.")
        X = dfp[num].copy()
    else:
        for f in features:
            if f not in dfp.columns:
                raise ValueError(f"Feature '{f}' not found in params.csv.")
        X = dfp[list(features)].copy()

    N = len(X)
    axis_names = list(df_paths.keys())
    Y_list, t_common = [], None

    for ax in axis_names:
        raw = _read_any(df_paths[ax])
        raw = _drop_indexish(raw)
        Y_axis, t_axis = _extract_timeseries_matrix(raw, n_expected=N)

        if t_common is None:
            t_common = t_axis
        else:
            if len(t_axis) != len(t_common):
                raise ValueError(f"T length must be equal across axes: {len(t_common)} vs {len(t_axis)} ({ax})")
        Y_list.append(Y_axis)

    Y_mv = np.stack(Y_list, axis=1)
    t = t_common
    X = X.copy()
    X.index = np.arange(N)

    print(f"[load] N={N} runs, A={len(axis_names)} axes, T={len(t)} steps, features={list(X.columns)}")
    return X, Y_mv, t, axis_names, None

# --------- Additional visualizations ----------
def plot_dtw_reordered_heatmap(dist_df, leaf_ids, out_dir, fname="dtw_reordered_heatmap.png"):
    uniq = np.unique(leaf_ids)
    clusters_raw = [list(np.where(leaf_ids == lid)[0]) for lid in uniq]
    sizes = [len(c) for c in clusters_raw]
    order = np.argsort([-s for s in sizes])
    ordered_clusters = [sorted(clusters_raw[i]) for i in order]
    ordered_labels = [dist_df.index[s] for cl in ordered_clusters for s in cl]
    D = dist_df.loc[ordered_labels, ordered_labels].values
    plt.figure(figsize=(7, 6.5))
    plt.imshow(D, aspect='auto', interpolation='nearest')
    plt.colorbar(label="DTW distance")
    plt.title("DTW distance heatmap (cluster ordered)")
    cur = 0
    for cl in ordered_clusters:
        sz = len(cl)
        plt.gca().add_patch(plt.Rectangle((cur-0.5, cur-0.5), sz, sz, fill=False, linewidth=1.2))
        cur += sz
    plt.xticks([]); plt.yticks([])
    path = os.path.join(out_dir, fname)
    plt.tight_layout(); plt.savefig(path, dpi=220); plt.close()
    print(f"[saved] {path}")

# --------- EXPORT CLUSTER MEMBERS ----------
def select_cluster_indices(leaf_ids, cluster_names: dict, select=None, leaf_id=None):
    lids = np.asarray(leaf_ids).astype(int)
    if leaf_id is not None:
        return np.where(lids == int(leaf_id))[0]
    if isinstance(select, str) and select:
        target_lids = [lid for lid, cname in cluster_names.items() if cname == select]
        if not target_lids:
            return np.array([], dtype=int)
        mask = np.zeros_like(lids, dtype=bool)
        for lid in target_lids:
            mask |= (lids == int(lid))
        return np.where(mask)[0]
    return np.array([], dtype=int)

def export_cluster_member_params(X_df: pd.DataFrame, idxs: np.ndarray, out_dir: str, cluster_label: str):
    os.makedirs(out_dir, exist_ok=True)
    sub = X_df.iloc[idxs].copy()
    sub.insert(0, "sample_id", sub.index)
    csv_path  = os.path.join(out_dir, f"{cluster_label}_params.csv")
    xlsx_path = os.path.join(out_dir, f"{cluster_label}_params.xlsx")
    sub.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
        sub.to_excel(writer, index=False, sheet_name="params")
    print(f"[saved] {csv_path}")
    print(f"[saved] {xlsx_path}")

def export_cluster_member_plots(
    Y_mv, t, idxs: np.ndarray, axis_names, out_dir: str, cluster_label: str,
    normalize=False, show_cluster_mean=False, medoid_idx: int | None = None,
):
    if idxs.size == 0:
        print("[warn] export_cluster_member_plots: empty index set")
        return

    base_dir = os.path.join(out_dir, f"cluster_members_{cluster_label}")
    os.makedirs(base_dir, exist_ok=True)

    name_to_idx = {name.upper(): i for i, name in enumerate(axis_names)}
    i_pop = name_to_idx["POPULATION"]
    i_ind = name_to_idx["INDUSTRIAL_OUTPUT"]
    i_indpc = name_to_idx["INDUSTRIAL_OUTPUT_PER_CAPITA"]
    i_pol = name_to_idx["PERSISTENT_POLLUTION"]

    Y_pop_all = Y_mv[:, i_pop, :]
    Y_ind_all = Y_mv[:, i_ind, :]
    Y_indpc_all = Y_mv[:, i_indpc, :]
    Y_pol_all = Y_mv[:, i_pol, :]

    def _row_minmax(x):
        x = np.asarray(x, dtype=float)
        mn, mx = float(np.min(x)), float(np.max(x))
        span = mx - mn if mx > mn else 1.0
        return (x - mn) / span

    med_pop = med_ind = med_indpc = med_pol = None
    if medoid_idx is not None:
        med_pop = Y_pop_all[medoid_idx].astype(float)
        med_ind = Y_ind_all[medoid_idx].astype(float)
        med_indpc = Y_indpc_all[medoid_idx].astype(float)
        med_pol = Y_pol_all[medoid_idx].astype(float)
        if normalize:
            med_pop = _row_minmax(med_pop)
            med_ind = _row_minmax(med_ind)
            med_indpc = _row_minmax(med_indpc)
            med_pol = _row_minmax(med_pol)

    for gi in idxs:
        yp = Y_pop_all[gi].astype(float)
        yi = Y_ind_all[gi].astype(float)
        yipc = Y_indpc_all[gi].astype(float)
        yl = Y_pol_all[gi].astype(float)
        if normalize:
            yp = _row_minmax(yp); yi = _row_minmax(yi)
            yipc = _row_minmax(yipc); yl = _row_minmax(yl)

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(11.2, 11.5), constrained_layout=True)

        ax1.plot(t, yp, linewidth=2.2)
        if med_pop is not None: ax1.plot(t, med_pop, linewidth=2.8, alpha=0.95)
        ax1.set_title(f"{cluster_label} — sample_idx={gi}", pad=6)
        ax1.set_ylabel("Population", fontsize=16); ax1.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
        ax1.tick_params(labelbottom=False)

        ax2.plot(t, yi, linewidth=2.2)
        if med_ind is not None: ax2.plot(t, med_ind, linewidth=2.8, alpha=0.95)
        ax2.set_ylabel("Industrial Output", fontsize=16); ax2.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
        ax2.tick_params(labelbottom=False)

        ax3.plot(t, yipc, linewidth=2.2)
        if med_indpc is not None: ax3.plot(t, med_indpc, linewidth=2.8, alpha=0.95)
        ax3.set_ylabel("Industrial Output Per Capita", fontsize=16); ax3.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
        ax3.tick_params(labelbottom=False)

        ax4.plot(t, yl, linewidth=2.2)
        if med_pol is not None: ax4.plot(t, med_pol, linewidth=2.8, alpha=0.95)
        ax4.set_xlabel("Time", fontsize=16); ax4.set_ylabel("Persistent Pollution", fontsize=16)
        ax4.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)

        for ax in (ax1, ax2, ax3, ax4):
            ax.tick_params(axis="both", labelsize=12)
            ax.set_xlim(float(t[0]), float(t[-1])); ax.margins(x=0)
        if not normalize:
            for ax in (ax1, ax2, ax3, ax4):
                ymin, ymax = ax.get_ylim()
                if np.isfinite(ymin) and ymin >= 0: ax.set_ylim(bottom=0.0)
                ax.margins(y=0)

        fpath = os.path.join(base_dir, f"{cluster_label}_sample_{gi:04d}.png")
        fig.savefig(fpath, dpi=220); plt.close(fig)
        print(f"[saved] {fpath}")


def main():
    X_dtw, Y_mv_raw_dtw, t_dtw, axis_names_dtw, _ = load_from_tables(PARAMS_CSV, FEATURES, DF_TABLES_DTW)
    X_full, Y_mv_raw_full, t_full, axis_names_full, _ = load_from_tables(PARAMS_CSV, FEATURES, DF_TABLES_FULL)

    if not set(axis_names_dtw).issubset(set(axis_names_full)):
        raise ValueError("DTW axes are not a subset of the FULL axes.")
    assert X_dtw.shape[0] == X_full.shape[0], "DTW and FULL row counts differ."

    X = X_dtw.copy()
    sample_labels = X.index.to_numpy()

    for agg_mode in DTW_AGG_MODES:
        run_pipeline(X, X_dtw, Y_mv_raw_dtw, Y_mv_raw_full, t_full,
                     axis_names_dtw, axis_names_full, sample_labels, agg_mode)


def run_pipeline(X, X_dtw, Y_mv_raw_dtw, Y_mv_raw_full, t_full,
                 axis_names_dtw, axis_names_full, sample_labels, agg_mode):
    out_dir = OUT_DIR + f"_{agg_mode}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}\n[agg_mode={agg_mode}] OUT_DIR={out_dir}\n{'='*60}")
    print(f"[flow] DTW/tree: {len(sample_labels)} runs | Plots: using FULL time series.")

    Y_mv_dtw = normalize_outputs(Y_mv_raw_dtw, Y_NORM_MODE)

    if Y_mv_dtw.shape[1] == 1:
        print("[info] Single axis detected → 1D DTW")
        dist_df = dtw_pairwise_1d(Y_mv_dtw[:, 0, :], labels=sample_labels)
        axis_dtws = {str(axis_names_dtw[0]).upper(): dist_df}
    else:
        print(f"[info] Multiple axes detected → MV-DTW ({agg_mode})")
        dist_df, axis_dtws = dtw_pairwise_multi_stage2(
            Y_mv_dtw, axis_weights=None, axis_names=axis_names_dtw,
            return_axis_dtws=True, row_norm="none", labels=sample_labels
        )

    # sum mode: the /A division was applied inside dtw_pairwise_multi, undo it
    A = Y_mv_dtw.shape[1]
    if agg_mode == "sum" and A > 1:
        dist_df = pd.DataFrame(dist_df.values * A, index=dist_df.index, columns=dist_df.columns)
        axis_dtws = {k: pd.DataFrame(v.values * A, index=v.index, columns=v.columns)
                     for k, v in axis_dtws.items()}

    tree = TreeForecast(
        target_type='multi', max_features=None, max_target=1, max_depth=4,
        min_samples_leaf=30, min_samples_split=30, split_style='custom',
        target_diff=False, lambda_decay=0.5, obj_weights=np.array([1.0, 0.1, 0.1]),
        verbose=False
    )
    print("[debug] fitting tree...")
    tree.fit(X, dist_df)

    print_and_save_splits(tree, list(X.columns), out_dir, save=SAVE_SPLITS_CSV)
    DEPTH_FOR_LEAF = tree.max_depth
    rules_df, leaf_ids = per_sample_rules(tree, X, out_dir, max_depth=DEPTH_FOR_LEAF, save=SAVE_PER_SAMPLE_RULES_CSV)

    cluster_names = make_cluster_names(leaf_ids)
    medoid_by_leaf, medoid_summary_df = compute_cluster_medoids(dist_df, leaf_ids)
    save_medoid_summary_csv(medoid_summary_df, cluster_names, os.path.join(out_dir, "cluster_medoids.csv"))

    # params / stage features
    df_params_all = pd.read_csv(PARAMS_CSV)
    stage_cols = FEATURES
    missing_cols = [c for c in stage_cols if c not in df_params_all.columns]
    if missing_cols:
        raise ValueError(f"Column(s) missing in params.csv for PCP: {missing_cols}")

    df_stage = df_params_all[stage_cols].copy()
    for yc in YEAR_CHOICES:
        df_stage[yc] = pd.to_numeric(df_stage[yc], errors="coerce").round().astype(int)
    df_stage.index = X.index

    # ========================================================
    # NEW: Export medoid parameters to Excel
    # ========================================================
    medoid_param_rows = []
    for lid, med_sid in medoid_by_leaf.items():
        cname = cluster_names.get(int(lid), f"leaf {int(lid)}")
        param_dict = {}
        if med_sid in df_stage.index:
            param_dict = df_stage.loc[med_sid].to_dict()
        row = {"cluster": cname, "leaf_id": int(lid), "medoid_sample_id": int(med_sid)}
        row.update(param_dict)
        medoid_param_rows.append(row)

    df_med_params = pd.DataFrame(medoid_param_rows)
    med_xlsx = os.path.join(out_dir, "cluster_medoid_params.xlsx")
    _engine = "xlsxwriter"
    try:
        import xlsxwriter  # noqa: F401
    except Exception:
        _engine = "openpyxl"
    with pd.ExcelWriter(med_xlsx, engine=_engine) as w:
        df_med_params.to_excel(w, index=False, sheet_name="medoid_params")
    print(f"[saved] {med_xlsx}")

    # PCP
    plot_pcp_per_cluster_global_feature_axes(
        X_df=df_stage, leaf_ids=leaf_ids, cluster_names=cluster_names,
        out_dir=out_dir, subdir="pcp_by_cluster", max_clusters=None, pad_frac=0.0
    )

    # ===== FULL series =====
    axis_names = axis_names_full
    Y_mv_full_real = Y_mv_raw_full
    Y_mv_full_std = normalize_outputs(Y_mv_raw_full, 'standardize')

    name_to_idx = {name.upper(): i for i, name in enumerate(axis_names)}
    i_pop = name_to_idx.get("POPULATION")
    i_ind = name_to_idx.get("INDUSTRIAL_OUTPUT")
    i_indpc = name_to_idx.get("INDUSTRIAL_OUTPUT_PER_CAPITA")
    i_pol = name_to_idx.get("PERSISTENT_POLLUTION")

    missing = [k for k, v in {"POPULATION": i_pop, "INDUSTRIAL_OUTPUT": i_ind,
               "INDUSTRIAL_OUTPUT_PER_CAPITA": i_indpc, "PERSISTENT_POLLUTION": i_pol}.items() if v is None]
    if missing:
        raise ValueError(f"Stocks required for FULL plots not found: {missing}")

    pop_all = Y_mv_full_real[:, i_pop, :].astype(float)
    ind_all = Y_mv_full_real[:, i_ind, :].astype(float)
    indpc_all = Y_mv_full_real[:, i_indpc, :].astype(float)
    pol_all = Y_mv_full_real[:, i_pol, :].astype(float)

    fixed_ylims_real = {
        "pop": compute_global_ylim(pop_all, 0.05),
        "ind": compute_global_ylim(ind_all, 0.05),
        "indpc": compute_global_ylim(indpc_all, 0.05),
        "pol": compute_global_ylim(pol_all, 0.05),
    }

    # REAL
    plot_per_leaf_series_4x1_world3(
        Y_population=Y_mv_full_real[:, i_pop, :], Y_industrial=Y_mv_full_real[:, i_ind, :],
        Y_industrial_pc=Y_mv_full_real[:, i_indpc, :], Y_pollution=Y_mv_full_real[:, i_pol, :],
        t=t_full, leaf_ids=leaf_ids, rules_df=rules_df,
        out_dir=os.path.join(out_dir, "plots_real"),
        normalize_series=False,
        cluster_names=cluster_names, fixed_ylims=fixed_ylims_real,
        medoid_by_leaf=medoid_by_leaf, X_df=df_stage, sample_ids=sample_labels, file_suffix="real",
    )

    # Z-SCORE
    plot_per_leaf_series_4x1_world3(
        Y_population=Y_mv_full_std[:, i_pop, :], Y_industrial=Y_mv_full_std[:, i_ind, :],
        Y_industrial_pc=Y_mv_full_std[:, i_indpc, :], Y_pollution=Y_mv_full_std[:, i_pol, :],
        t=t_full, leaf_ids=leaf_ids, rules_df=rules_df,
        out_dir=os.path.join(out_dir, "plots_zscore"),
        normalize_series=False,
        pop_label="Population (z-score)", ind_label="Industrial Output (z-score)",
        indpc_label="Industrial Output Per Capita (z-score)", pol_label="Persistent Pollution (z-score)",
        cluster_names=cluster_names,
        medoid_by_leaf=medoid_by_leaf, X_df=df_stage, sample_ids=sample_labels, file_suffix="zscore",
    )

    # MEDOID ONLY PLOTS
    plot_cluster_medoids_4x1_world3(
        Y_population=Y_mv_full_real[:, i_pop, :], Y_industrial=Y_mv_full_real[:, i_ind, :],
        Y_industrial_pc=Y_mv_full_real[:, i_indpc, :], Y_pollution=Y_mv_full_real[:, i_pol, :],
        t=t_full, leaf_ids=leaf_ids, out_dir=os.path.join(out_dir, "plots_real"),
        medoid_by_leaf=medoid_by_leaf, X_df=df_stage, cluster_names=cluster_names,
        sample_ids=sample_labels, fixed_ylims=fixed_ylims_real, file_suffix="real",
    )

    plot_cluster_medoids_4x1_world3(
        Y_population=Y_mv_full_std[:, i_pop, :], Y_industrial=Y_mv_full_std[:, i_ind, :],
        Y_industrial_pc=Y_mv_full_std[:, i_indpc, :], Y_pollution=Y_mv_full_std[:, i_pol, :],
        t=t_full, leaf_ids=leaf_ids, out_dir=os.path.join(out_dir, "plots_zscore"),
        medoid_by_leaf=medoid_by_leaf, X_df=df_stage, cluster_names=cluster_names,
        sample_ids=sample_labels,
        pop_label="Population (z-score)", ind_label="Industrial Output (z-score)",
        indpc_label="Industrial Output Per Capita (z-score)", pol_label="Persistent Pollution (z-score)",
        file_suffix="zscore",
    )

    # Excel logs
    log_dtw_reorder_to_excel(dist_df, leaf_ids, rules_df, out_path=os.path.join(out_dir, "dtw_reordered_log.xlsx"))
    for ax_name, D_ax in axis_dtws.items():
        log_dtw_reorder_to_excel(D_ax, leaf_ids, rules_df, out_path=os.path.join(out_dir, f"dtw_{ax_name}_1d.xlsx"))

    try:
        plot_dtw_reordered_heatmap(dist_df, leaf_ids, out_dir)
    except Exception as e:
        print("[warn] heatmap:", e)

    # ==== cluster filter ====
    print("[info] computing run metrics")
    df_run = compute_run_metrics_world3(Y_mv_full_real, t_full, axis_names, leaf_ids, cluster_names)
    df_run["match"] = apply_user_criteria(df_run)

    select_dir = os.path.join(out_dir, "selected_clusters")
    os.makedirs(select_dir, exist_ok=True)
    df_run.to_csv(os.path.join(select_dir, "run_metrics.csv"), index=False)

    df_cluster = (
        df_run.groupby(["cluster", "leaf_id"])
        .agg(n_runs=("sample_id", "size"), n_match=("match", "sum"), frac_match=("match", "mean"))
        .reset_index()
    )
    df_cluster.to_csv(os.path.join(select_dir, "cluster_summary.csv"), index=False)

    selected = df_cluster[
        (df_cluster["n_match"] >= CLUSTER_MIN_MATCH) & (df_cluster["frac_match"] >= CLUSTER_MIN_FRAC)
    ]
    selected.to_csv(os.path.join(select_dir, "selected_clusters.csv"), index=False)

    selected_labels = selected["cluster"].dropna().unique().tolist()
    selected_leaf_ids = selected["leaf_id"].dropna().astype(int).unique().tolist()
    labels_all = np.array([cluster_names.get(int(l), f"C{int(l)}") for l in leaf_ids])

    pcp_sel_dir = os.path.join(select_dir, "pcp_selected")
    normal_sel_dir = os.path.join(select_dir, "normal_plots_selected")
    leaf_sel_dir = os.path.join(select_dir, "leaf_plots_selected")
    params_sel_dir = os.path.join(select_dir, "params_selected")
    for d in (pcp_sel_dir, normal_sel_dir, leaf_sel_dir, params_sel_dir):
        os.makedirs(d, exist_ok=True)

    if len(selected_labels) == 0:
        print("[warn] No selected clusters -> nothing to export.")
    else:
        idxs_sel = np.where(np.isin(labels_all, selected_labels))[0]
        if idxs_sel.size > 0:
            df_stage_sel = df_stage.iloc[idxs_sel].copy()
            leaf_ids_sel = leaf_ids[idxs_sel]
            plot_pcp_per_cluster_global_feature_axes(
                X_df=df_stage_sel, leaf_ids=leaf_ids_sel, cluster_names=cluster_names,
                out_dir=select_dir, subdir="pcp_selected", max_clusters=None, pad_frac=0.0
            )

        for cl in selected_labels:
            idxs_cl = np.where(labels_all == cl)[0]
            if idxs_cl.size == 0:
                continue
            medoid_sample_id = medoid_by_leaf[[lid for lid, cname in cluster_names.items() if cname == cl][0]]
            medoid_idx = int(np.where(sample_labels == medoid_sample_id)[0][0])

            export_cluster_member_plots(
                Y_mv=Y_mv_full_real, t=t_full, idxs=idxs_cl, axis_names=axis_names,
                out_dir=normal_sel_dir, cluster_label=cl, normalize=False, medoid_idx=medoid_idx,
            )
            export_cluster_member_plots(
                Y_mv=Y_mv_full_std, t=t_full, idxs=idxs_cl, axis_names=axis_names,
                out_dir=normal_sel_dir, cluster_label=f"{cl}_zscore", normalize=False, medoid_idx=medoid_idx,
            )
            export_cluster_member_params(X_df=df_stage, idxs=idxs_cl, out_dir=params_sel_dir, cluster_label=cl)

        src_leaf_real = os.path.join(out_dir, "plots_real", "leaf_plots")
        src_leaf_z = os.path.join(out_dir, "plots_zscore", "leaf_plots")
        for lid in selected_leaf_ids:
            for src, suffix in [(src_leaf_real, "real"), (src_leaf_z, "zscore")]:
                f = os.path.join(src, f"leaf_{int(lid)}_WORLD3_4x1_{suffix}.png")
                if os.path.exists(f):
                    shutil.copy2(f, os.path.join(leaf_sel_dir, os.path.basename(f)))
                else:
                    print(f"[warn] missing leaf {suffix}: {f}")

    print(selected)

    # --- Rule log table (plain text) ---
    log_rules_table_to_txt(
        rules_df=rules_df,
        leaf_ids=leaf_ids,
        cluster_names=cluster_names,
        X_df=df_stage,
        out_path=os.path.join(out_dir, "cluster_rules_table.txt")
    )

if __name__ == "__main__":
    main()
