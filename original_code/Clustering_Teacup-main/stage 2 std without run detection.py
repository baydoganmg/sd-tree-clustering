# -*- coding: utf-8 -*-
"""
Stage-2 (ROOM TEMP) — Tree-based clustering with DTW + rule extraction

"""

import os
import re
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from mt_tree import TreeForecast

# ===================== DTW (Numba, 1D) =====================
@njit(cache=True)
def dtw_distance_1d_numba(a, b):
    a = a.ravel(); b = b.ravel()
    n = a.shape[0]; m = b.shape[0]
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
            x = D[i - 1, j]; y = D[i, j - 1]; z = D[i - 1, j - 1]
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
            D[i, j] = d; D[j, i] = d
    return D

def dtw_pairwise_1d(Y_2d: np.ndarray, labels=None) -> pd.DataFrame:
    Y = np.asarray(Y_2d, dtype=np.float64)
    D = dtw_pairwise_matrix_numba(Y)
    if labels is None:
        labels = np.arange(Y.shape[0])
    return pd.DataFrame(D, index=labels, columns=labels)

# ===================== CONFIG =====================
PARAMS_CSV = r"C:\Users\ASUS\Desktop\teacupmulti_0605\params.csv"
DF_TABLES_DTW = {
    "ART": r"C:\Users\ASUS\Desktop\teacupmulti_0605\series_art_dtw.csv",
    "PRT": r"C:\Users\ASUS\Desktop\teacupmulti_0605\series_prt_dtw.csv",
}
DF_TABLES_FULL = {
    "ART": r"C:\Users\ASUS\Desktop\teacupmulti_0605\series_art.csv",
    "PRT": r"C:\Users\ASUS\Desktop\teacupmulti_0605\series_prt.csv",
}
FEATURES = ["temperature_adjustment_delay", "perception_delay"]
OUT_DIR = r"C:\Users\ASUS\Desktop\teacupmulti_0605\stage2_out_max_depth=4_1005"

Y_NORM_MODE = "standardize"
TIME_START  = 0.0
TIME_STEP   = 0.125
SAVE_SPLITS_CSV           = False
SAVE_PER_SAMPLE_RULES_CSV = False

DTW_AGG_MODES = ["sum"]  #sum

# ===================== HELPERS =====================
def try_many_calls(obj, meth_name, positional_arg_candidates=(), kw_candidate_sets=()):
    meth = getattr(obj, meth_name, None)
    if meth is None:
        raise AttributeError(f"{meth_name} not found on {obj}")
    last_err = None
    if not positional_arg_candidates: positional_arg_candidates = [()]
    if not kw_candidate_sets:         kw_candidate_sets = [dict()]
    for pos in positional_arg_candidates:
        for kw in kw_candidate_sets:
            try:
                return meth(*pos, **kw)
            except Exception as e:
                last_err = e
    raise last_err or RuntimeError(f"All {meth_name} call variants failed.")

# ===================== NORMALIZE =====================
def normalize_outputs(Y_mv: np.ndarray, mode: str):
    if mode is None:
        return Y_mv
    Y = np.asarray(Y_mv, dtype=np.float64).copy()
    N, A, T = Y.shape
    if mode == 'standardize':
        for a in range(A):
            A2 = Y[:, a, :].copy()
            maxabs = np.nanmax(np.abs(A2))
            if np.isfinite(maxabs) and maxabs > 1e150:
                A2 = A2 / (10.0 ** (int(np.floor(np.log10(maxabs))) - 140))
            mean = 0.0; M2 = 0.0; count = 0
            it = np.nditer(A2, flags=['multi_index'])
            while not it.finished:
                x = float(it[0])
                if np.isfinite(x):
                    count += 1; delta = x - mean; mean += delta / count; M2 += delta * (x - mean)
                it.iternext()
            std = np.sqrt(M2 / max(count, 1)) if count > 1 else 1.0
            if not np.isfinite(std) or std == 0.0: std = 1.0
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
                mn = float(np.nanmin(Y[n, a, :])); mx = float(np.nanmax(Y[n, a, :]))
                span = mx - mn if mx > mn else 1.0
                Y[n, a, :] = (Y[n, a, :] - mn) / span
        return Y
    raise ValueError("Unknown normalization mode")

# ===================== MV-DTW =====================
def dtw_pairwise_multi_stage2(Y_mv, axis_weights=None, axis_names=None,
                               return_axis_dtws=False, row_norm="none", labels=None):
    Y_mv = np.asarray(Y_mv, dtype=float)
    if Y_mv.ndim != 3: raise ValueError("Y_mv must be (N, A, T)")
    N, A, T = Y_mv.shape
    w = np.ones(A, dtype=float) if axis_weights is None else np.asarray(axis_weights, dtype=float).reshape(-1)
    if axis_names is None: axis_names = [f"AXIS{a}" for a in range(A)]
    if labels is None:     labels = np.arange(N)
    def _row_minmax(Y2d):
        mn = Y2d.min(axis=1, keepdims=True); mx = Y2d.max(axis=1, keepdims=True)
        return (Y2d - mn) / np.where((mx - mn) == 0, 1.0, (mx - mn))
    print(f"[info] MV-DTW: N={N}, A={A}, T={T}, weights={w.tolist()}, row_norm={row_norm}", flush=True)
    D_total = None; axis_dtws = {}
    for a in range(A):
        Y_axis = Y_mv[:, a, :]
        Yn = _row_minmax(Y_axis) if row_norm == "per_series" else Y_axis
        D_a = dtw_pairwise_1d(Yn, labels=labels)
        axis_dtws[str(axis_names[a]).upper()] = D_a
        D_total = (w[a] * D_a.values) if D_total is None else (D_total + w[a] * D_a.values)
    # Take the mean (not the sum) — distance comparable regardless of the number of outputs
    df_total = pd.DataFrame(D_total / A, index=labels, columns=labels)
    return (df_total, axis_dtws) if return_axis_dtws else df_total

# ===================== RULE PARSING =====================
def parse_constraints_from_path_text(path_text: str):
    bounds = {}
    if not isinstance(path_text, str) or not path_text.strip(): return bounds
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
            if val < bd["high"] or (val == bd["high"] and op == "<=" and not bd["high_inc"]):
                bd["high"] = val; bd["high_inc"] = (op == "<=")
        else:
            if val > bd["low"] or (val == bd["low"] and op == ">=" and not bd["low_inc"]):
                bd["low"] = val; bd["low_inc"] = (op == ">=")
        bounds[name] = bd
    return bounds

def format_constraints_compact(bounds: dict, max_items: int = 14) -> str:
    items = []
    for name, bd in bounds.items():
        lo = bd.get("low", -np.inf); hi = bd.get("high", np.inf)
        lo_inc = bd.get("low_inc", False); hi_inc = bd.get("high_inc", False)
        if np.isfinite(lo) and np.isfinite(hi):
            s = f"{lo:.6g} {'≤' if lo_inc else '<'} {name} {'≤' if hi_inc else '<'} {hi:.6g}"
        elif np.isfinite(hi):
            s = f"{name} {'≤' if hi_inc else '<'} {hi:.6g}"
        elif np.isfinite(lo):
            s = f"{name} {'≥' if lo_inc else '>'} {lo:.6g}"
        else:
            s = f"{name}: (no bounds)"
        items.append(s)
    items.sort()
    if len(items) > max_items: items = items[:max_items] + ["…"]
    return "\n".join("• " + it for it in items)

# ===================== TREE HELPERS =====================
def print_and_save_splits(tree, X_cols, out_dir, save=True):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    if hasattr(tree, "splits"):
        for pos in [(), (getattr(tree, "Tree", None),), ([],)]:
            try:
                s = try_many_calls(tree, "splits", [pos], [dict(), dict(split_list=[])])
                rows = [{"split": str(x)} for x in s] if isinstance(s, (list, tuple)) else [{"split": str(s)}]
                if rows: break
            except Exception: continue
    if not rows:
        if hasattr(tree, "print_tree"):
            try:
                txt = str(tree.print_tree())
                rows = [{"split": ln} for ln in txt.splitlines() if ln.strip()] or [{"split": "NA"}]
            except Exception: rows = [{"split": "NA"}]
        else: rows = [{"split": "NA"}]
    df = pd.DataFrame(rows)
    if save:
        df.to_csv(os.path.join(out_dir, "splits.csv"), index=False)
        print(f"[saved] splits.csv (rows: {len(df)})")
    return df

def per_sample_rules(tree, X_df, out_dir, max_depth, save=True):
    os.makedirs(out_dir, exist_ok=True)
    n = len(X_df); leaf_ids = None
    for kw in [{"depth": max_depth}, {"max_depth": max_depth}, {}]:
        try:
            leaf_ids = np.asarray(tree.apply(X_df, **kw)).astype(int).reshape(-1); break
        except Exception: continue
    if leaf_ids is None:
        leaf_ids = np.empty(n, dtype=int)
        for i in range(n):
            for kw in [{"depth": max_depth}, {"max_depth": max_depth}, {}]:
                try:
                    leaf_ids[i] = int(tree.apply(X_df.iloc[[i]], **kw)); break
                except Exception: leaf_ids[i] = -1
    raw_txt, merged_txt = [], []
    for i in range(n):
        txt = ""
        if hasattr(tree, "printRule"):
            for v in [{"depth": max_depth, "node": getattr(tree, "Tree", None), "leaf_info_list": []},
                      {"max_depth": max_depth, "node": getattr(tree, "Tree", None), "leaf_info_list": []},
                      {"depth": max_depth}, {"max_depth": max_depth}, {}]:
                try:
                    msgs = tree.printRule(X_df.iloc[[i]], **v)
                    txt = "\n".join(str(m) for m in msgs) if isinstance(msgs, (list, tuple)) else str(msgs)
                    break
                except Exception: continue
        raw_txt.append(txt)
        merged_txt.append(format_constraints_compact(parse_constraints_from_path_text(txt), max_items=24))
    df = pd.DataFrame({"sample_id": X_df.index, "leaf_id": leaf_ids,
                        "path_text": raw_txt, "path_constraints": merged_txt})
    if save:
        df.to_csv(os.path.join(out_dir, "per_sample_rules.csv"), index=False)
        print("[saved] per_sample_rules.csv")
    return df, leaf_ids

# ===================== CLUSTER NAMES / MEDOIDS =====================
def make_cluster_names(leaf_ids):
    lids = np.asarray(leaf_ids).astype(int)
    sizes = sorted([(lid, int(np.sum(lids == lid))) for lid in np.unique(lids)], key=lambda x: -x[1])
    return {int(lid): f"C{rank}" for rank, (lid, _) in enumerate(sizes, 1)}

def _cluster_sort_key(x):
    m = re.fullmatch(r"C(\d+)", str(x))
    return (0, int(m.group(1))) if m else (1, str(x))

def compute_cluster_medoids(dist_df, leaf_ids):
    lids = np.asarray(leaf_ids).astype(int); sample_ids = np.asarray(dist_df.index)
    medoid_by_leaf = {}; rows = []
    for lid in np.unique(lids):
        member_pos = np.where(lids == int(lid))[0]
        if member_pos.size == 0: continue
        member_ids = sample_ids[member_pos]
        subD = dist_df.loc[member_ids, member_ids].to_numpy(dtype=float)
        sums = subD.sum(axis=1); loc = int(np.argmin(sums))
        medoid_by_leaf[int(lid)] = member_ids[loc]
        rows.append({"leaf_id": int(lid), "cluster_name": None,
                     "medoid_sample_id": member_ids[loc], "cluster_size": int(member_pos.size),
                     "within_cluster_distance_sum": float(sums[loc])})
    return medoid_by_leaf, pd.DataFrame(rows)

def format_param_block(param_series, max_per_col=12):
    items = [f"{k} = {float(v):.6g}" for k, v in param_series.items()]
    if not items: return "Medoid parameters\n(no parameters)", ""
    if len(items) <= max_per_col:
        return "Medoid parameters\n" + "\n".join(items), ""
    mid = (len(items) + 1) // 2
    return "Medoid parameters\n" + "\n".join(items[:mid]), "\n".join(items[mid:])

def save_medoid_summary_csv(medoid_summary_df, cluster_names, out_path):
    df = medoid_summary_df.copy()
    if not df.empty: df["cluster_name"] = df["leaf_id"].map(cluster_names)
    df.to_csv(out_path, index=False); print(f"[saved] {out_path}")

def compute_global_ylim(Y, pad_ratio=0.03):
    arr = np.asarray(Y, dtype=float)
    y_min = float(np.nanmin(arr)); y_max = float(np.nanmax(arr))
    if not np.isfinite(y_min) or not np.isfinite(y_max): return None
    if y_min == y_max:
        pad = 1.0 if y_min == 0 else abs(y_min) * 0.05
        return (y_min - pad, y_max + pad)
    span = y_max - y_min
    return (y_min - span * pad_ratio, y_max + span * pad_ratio)


_DARK_COLORS = [
    "#0055CC", "#CC0000", "#007700", "#6600CC",
    "#884400", "#CC0088", "#444444", "#888800",
    "#007799", "#CC5500",
]

def _get_color_map(uniq_lids):
    return {lid: _DARK_COLORS[i % len(_DARK_COLORS)] for i, lid in enumerate(uniq_lids)}

# ===================== PER-LEAF PLOT =====================
def plot_per_leaf_series_2x1(
    Y_primary, Y_secondary, t, leaf_ids, rules_df, out_dir,
    normalize_series=False,
    primary_label="ART", secondary_label="PRT",
    title_fontsize=32, axis_label_fontsize=28, tick_fontsize=24,
    line_width=3.5, show_mean=False, show_median=False,
    per_series_alpha=0.55, per_series_lw=2.0,
    cluster_names=None, medoid_by_leaf=None, X_df=None, sample_ids=None,
    ylims_primary=None, ylims_secondary=None,
):
    import matplotlib.patheffects
    outp = os.path.join(out_dir, "leaf_plots"); os.makedirs(outp, exist_ok=True)

    def minmax_norm_rows(A):
        A = np.asarray(A, dtype=float)
        mn = A.min(axis=1, keepdims=True); mx = A.max(axis=1, keepdims=True)
        return (A - mn) / np.where((mx - mn) == 0, 1.0, (mx - mn))

    Yp = minmax_norm_rows(Y_primary) if normalize_series else np.asarray(Y_primary, dtype=float)
    Ys = minmax_norm_rows(Y_secondary) if normalize_series else np.asarray(Y_secondary, dtype=float)

    sample_ids_arr = np.asarray(sample_ids) if sample_ids is not None else None
    leaf_ids_arr = np.asarray(leaf_ids).astype(int)
    lids = np.unique(leaf_ids_arr)

    for lid in lids:
        idxs = np.where(leaf_ids_arr == int(lid))[0]
        if idxs.size == 0: continue
        medoid_sample_id = None; medoid_pos = None
        if medoid_by_leaf is not None and sample_ids_arr is not None:
            medoid_sample_id = medoid_by_leaf.get(int(lid))
            if medoid_sample_id is not None:
                found = np.where(sample_ids_arr == medoid_sample_id)[0]
                if found.size > 0: medoid_pos = int(found[0])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(22, 16), constrained_layout=True)

        Y_leaf_1 = Yp[idxs]
        cmap = plt.cm.get_cmap("tab20", max(len(idxs), 1))
        for k, series in enumerate(Y_leaf_1):
            ax1.plot(t, series, linewidth=per_series_lw, alpha=per_series_alpha, color=cmap(k))
        if medoid_pos is not None:
            ax1.plot(t, Yp[medoid_pos], linewidth=line_width + 2.0, alpha=1.0, color="crimson",
                     zorder=5, label="medoid", solid_capstyle="round",
                     path_effects=[matplotlib.patheffects.withStroke(linewidth=line_width + 6.0, foreground="white")])
            ax1.legend(fontsize=26, loc="upper right", framealpha=0.92, borderpad=0.8,
                       handlelength=2.5, handletextpad=0.8, edgecolor="black", fancybox=False)
        elif show_mean:
            ax1.plot(t, Y_leaf_1.mean(axis=0), linewidth=line_width, alpha=0.98)
        if show_median:
            ax1.plot(t, np.median(Y_leaf_1, axis=0), linewidth=line_width * 0.9, alpha=0.9, linestyle="--")
        cname = cluster_names.get(int(lid), f"leaf {int(lid)}") if cluster_names else f"leaf {int(lid)}"
        ax1.set_title(f"{cname} (leaf {int(lid)}) — n={len(idxs)}", fontsize=title_fontsize, pad=12)
        ax1.set_ylabel(primary_label, fontsize=axis_label_fontsize)
        if ylims_primary is not None: ax1.set_ylim(*ylims_primary)
        ax1.grid(True, which="both", alpha=0.22, linestyle="--", linewidth=0.7)
        ax1.tick_params(labelbottom=False, labelsize=tick_fontsize)

        Y_leaf_2 = Ys[idxs]
        for k, series in enumerate(Y_leaf_2):
            ax2.plot(t, series, linewidth=per_series_lw, alpha=per_series_alpha, color=cmap(k))
        if medoid_pos is not None:
            ax2.plot(t, Ys[medoid_pos], linewidth=line_width + 2.0, alpha=1.0, color="crimson",
                     zorder=5, label="medoid", solid_capstyle="round",
                     path_effects=[matplotlib.patheffects.withStroke(linewidth=line_width + 6.0, foreground="white")])
            ax2.legend(fontsize=26, loc="upper right", framealpha=0.92, borderpad=0.8,
                       handlelength=2.5, handletextpad=0.8, edgecolor="black", fancybox=False)
        elif show_mean:
            ax2.plot(t, Y_leaf_2.mean(axis=0), linewidth=line_width, alpha=0.98)
        if show_median:
            ax2.plot(t, np.median(Y_leaf_2, axis=0), linewidth=line_width * 0.9, alpha=0.9, linestyle="--")
        ax2.set_ylabel(secondary_label, fontsize=axis_label_fontsize)
        ax2.set_xlabel("Time", fontsize=axis_label_fontsize)
        if ylims_secondary is not None: ax2.set_ylim(*ylims_secondary)
        ax2.grid(True, which="both", alpha=0.22, linestyle="--", linewidth=0.7)
        ax2.tick_params(labelsize=tick_fontsize)

        fpath = os.path.join(outp, f"leaf_{int(lid)}_ARTPRT.png")
        fig.savefig(fpath, dpi=150, bbox_inches="tight")
        plt.close(fig); print(f"[saved] {fpath}")

# ===================== SCATTER (labels only) =====================
def plot_feature_scatter_with_cluster_labels(
    X_df, leaf_ids, cluster_names, features=None, out_dir=".",
    fname="cluster_scatter_labels.png", point_size=160, text_size=16,
    y_text_offset_frac=0.014, figsize=(22, 18),
    bold_labels=True, hide_legend=False
):
    os.makedirs(out_dir, exist_ok=True)
    if features is None:
        num = X_df.select_dtypes(include=[np.number]).columns.tolist()
        features = (num[0], num[1])
    fx, fy = features
    x = X_df[fx].astype(float).to_numpy(); y = X_df[fy].astype(float).to_numpy()
    lids = np.asarray(leaf_ids).astype(int)
    labels = np.array([cluster_names.get(int(l), f"leaf{int(l)}") for l in lids], dtype=object)
    uniq_lids = sorted(np.unique(lids).tolist(),
                       key=lambda lid: _cluster_sort_key(cluster_names.get(int(lid), f"leaf{int(lid)}")))
    color_map_lid = _get_color_map(uniq_lids)
    color_map_name = {cluster_names.get(int(lid), f"leaf{int(lid)}"): color_map_lid[lid] for lid in uniq_lids}

    fig, ax = plt.subplots(figsize=figsize)
    for lid in uniq_lids:
        m = (lids == int(lid))
        cname = cluster_names.get(int(lid), f"leaf{int(lid)}")
        ax.scatter(x[m], y[m], s=point_size, alpha=0.85, linewidths=0,
                   color=color_map_lid[lid], label=cname)
    y_span = np.nanmax(y) - np.nanmin(y)
    if not np.isfinite(y_span) or y_span == 0: y_span = 1.0
    dy = y_span * y_text_offset_frac
    for xi, yi, txt in zip(x, y, labels):
        ax.text(xi, yi + dy, str(txt), fontsize=max(1, int(text_size) + 2),
                weight="bold" if bold_labels else "normal",
                color=color_map_name.get(txt, "black"),
                alpha=0.85, ha="center", va="bottom")
    ax.set_xlabel(str(fx), fontsize=22); ax.set_ylabel(str(fy), fontsize=22)
    ax.tick_params(labelsize=18)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)
    ax.set_title(f"Scatter ({fx} vs {fy}) — N={len(x)}", fontsize=22)
    if not hide_legend: ax.legend(title="Cluster", fontsize=14, title_fontsize=15,
                                  frameon=True, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=250)
    plt.close(fig); print(f"[saved] {os.path.join(out_dir, fname)}")

def make_mini_timeseries_image(t, series_list, labels, colors=None, figsize=(3.5, 2.5), dpi=150):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for i, (s, lbl) in enumerate(zip(series_list, labels)):
        c = colors[i] if colors and i < len(colors) else None
        ax.plot(t, s, label=lbl, linewidth=1.6, color=c)
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig); buf.seek(0)
    return plt.imread(buf)

def _repel_offsets(positions, min_dist=110, max_iter=200, step=0.5):
    """
    positions: list of [ox, oy] display offsets (points).
    Iterative repel: pushes overlapping items away from each other.
    The initial direction is preserved (normalized).
    """
    pos = [list(p) for p in positions]
    n = len(pos)
    for _ in range(max_iter):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                dist = (dx**2 + dy**2) ** 0.5
                if dist < min_dist:
                    if dist < 1e-6:
                        # fully overlapping: small random push
                        angle = (i * 2.4) % (2 * 3.14159)
                        dx = min_dist * 0.5 * (0.5 + 0.5 * (i % 2))
                        dy = min_dist * 0.5 * (0.5 + 0.5 * (j % 2))
                        pos[i][0] += dx; pos[i][1] += dy
                        pos[j][0] -= dx; pos[j][1] -= dy
                    else:
                        push = (min_dist - dist) / 2.0 * step
                        nx = dx / dist * push; ny = dy / dist * push
                        pos[i][0] += nx; pos[i][1] += ny
                        pos[j][0] -= nx; pos[j][1] -= ny
                    moved = True
        if not moved:
            break
    return pos

def _smart_initial_offsets(medoid_data, x_mid, y_mid, base_r=90):
    """
    Determines a direction for each medoid relative to the scatter center,
    then places it into 4 quadrants based on the medoid coordinates.
    """
    offsets = []
    for d in medoid_data:
        xm, ym = d["xm"], d["ym"]
        dx = xm - x_mid; dy = ym - y_mid
        norm = (dx**2 + dy**2) ** 0.5
        if norm < 1e-6:
            ox, oy = base_r, base_r
        else:
            ox = (dx / norm) * base_r
            oy = (dy / norm) * base_r
        offsets.append([ox, oy])
    return offsets

# ===================== SCATTER WITH MEDOIDS =====================
def plot_scatter_medoids(
    X_df, leaf_ids, cluster_names, medoid_by_leaf, sample_ids,
    t_series, medoid_series_dict, series_names, out_dir, rules_df=None,
    fname="scatter_medoids.png", features=None,
    point_size=120, medoid_point_size=280, figsize=(22, 18),
    zoom=0.55, hide_legend=False,
):
    """
    Mini plots are placed inside the cluster bounding box with a fixed zoom.
    Overlap avoidance: 5x5 grid + minimum-overlap guarantee.
    Large axis fonts.
    """
    import matplotlib.cm as cm
    os.makedirs(out_dir, exist_ok=True)
    if features is None:
        num = X_df.select_dtypes(include=[np.number]).columns.tolist()
        x_col, y_col = num[0], num[1]
    else:
        x_col, y_col = features

    x = X_df[x_col].astype(float).to_numpy()
    y = X_df[y_col].astype(float).to_numpy()
    lids = np.asarray(leaf_ids).astype(int)
    uniq_lids = sorted(np.unique(lids).tolist(),
                       key=lambda lid: _cluster_sort_key(cluster_names.get(int(lid), f"leaf{int(lid)}")))
    color_map = _get_color_map(uniq_lids)
    sample_ids_arr = np.asarray(sample_ids)

    fig, ax = plt.subplots(figsize=figsize)

    # Scatter points
    for lid in uniq_lids:
        m = (lids == int(lid))
        ax.scatter(x[m], y[m], s=point_size, alpha=0.92, linewidths=0,
                   color=color_map[lid],
                   label=cluster_names.get(int(lid), f"leaf{int(lid)}"))

    # Bounding boxes + compute limits
    cluster_boxes = {}
    for lid in uniq_lids:
        m2 = (lids == int(lid))
        if not np.any(m2): continue
        if rules_df is not None:
            tmp = rules_df[rules_df["leaf_id"].astype(int) == int(lid)]
            all_bx, all_by = [], []
            for txt in tmp["path_text"].astype(str):
                b = parse_constraints_from_path_text(txt)
                if x_col in b:
                    bx = b[x_col]
                    all_bx.append((bx["low"]  if np.isfinite(bx["low"])  else None,
                                   bx["high"] if np.isfinite(bx["high"]) else None))
                if y_col in b:
                    by = b[y_col]
                    all_by.append((by["low"]  if np.isfinite(by["low"])  else None,
                                   by["high"] if np.isfinite(by["high"]) else None))
            x_lo = min((v[0] for v in all_bx if v[0] is not None), default=float(np.min(x[m2])))
            x_hi = max((v[1] for v in all_bx if v[1] is not None), default=float(np.max(x[m2])))
            y_lo = min((v[0] for v in all_by if v[0] is not None), default=float(np.min(y[m2])))
            y_hi = max((v[1] for v in all_by if v[1] is not None), default=float(np.max(y[m2])))
        else:
            xc, yc = x[m2], y[m2]
            px = (np.max(xc)-np.min(xc))*0.04 if np.max(xc)>np.min(xc) else 0.5
            py = (np.max(yc)-np.min(yc))*0.04 if np.max(yc)>np.min(yc) else 0.5
            x_lo, x_hi = float(np.min(xc))-px, float(np.max(xc))+px
            y_lo, y_hi = float(np.min(yc))-py, float(np.max(yc))+py
        cluster_boxes[int(lid)] = (x_lo, x_hi, y_lo, y_hi)
        ax.add_patch(plt.Rectangle((x_lo, y_lo), x_hi-x_lo, y_hi-y_lo,
                                   linewidth=2.2, edgecolor=color_map[lid],
                                   facecolor=color_map[lid], alpha=0.18, zorder=0))

    # Medoid 
    y_range = np.nanmax(y) - np.nanmin(y) if np.nanmax(y) != np.nanmin(y) else 1.0
    for lid in uniq_lids:
        mid = medoid_by_leaf.get(int(lid))
        if mid is None: continue
        found = np.where(sample_ids_arr == mid)[0]
        if found.size == 0: continue
        pos = int(found[0])
        xm, ym_v = x[pos], y[pos]
        col = color_map[lid]
        ax.scatter([xm], [ym_v], s=medoid_point_size, facecolors="none",
                   edgecolors="black", linewidths=1.8, zorder=6)

   
    fig.canvas.draw()
    max_box_px_w = 0; max_box_px_h = 0
    for lid, (x_lo, x_hi, y_lo, y_hi) in cluster_boxes.items():
        p0 = ax.transData.transform((x_lo, y_lo))
        p1 = ax.transData.transform((x_hi, y_hi))
        max_box_px_w = max(max_box_px_w, abs(p1[0]-p0[0]))
        max_box_px_h = max(max_box_px_h, abs(p1[1]-p0[1]))

    MINI_PX_W = 525.0; MINI_PX_H = 375.0
    fixed_zoom = min(
        max_box_px_w * 0.55 / MINI_PX_W,
        max_box_px_h * 0.50 / MINI_PX_H,
        zoom
    )
    fixed_zoom = max(fixed_zoom, 0.18)

    def px_to_data_w(px_w):
        inv = ax.transData.inverted()
        p0d = inv.transform((0, 0)); p1d = inv.transform((px_w, 0))
        return abs(p1d[0] - p0d[0])
    def px_to_data_h(px_h):
        inv = ax.transData.inverted()
        p0d = inv.transform((0, 0)); p1d = inv.transform((0, px_h))
        return abs(p1d[1] - p0d[1])

    mini_data_w = px_to_data_w(fixed_zoom * MINI_PX_W)
    mini_data_h = px_to_data_h(fixed_zoom * MINI_PX_H)

    placed = []  # (cx, cy, dw, dh)

    def overlaps(cx, cy):
        for (px2, py2, pw2, ph2) in placed:
            if (abs(cx - px2) < (mini_data_w + pw2) / 2.0 * 0.80 and
                abs(cy - py2) < (mini_data_h + ph2) / 2.0 * 0.80):
                return True
        return False

    def clamp(cx, cy, x_lo, x_hi, y_lo, y_hi):
        cx = np.clip(cx, x_lo + mini_data_w/2, x_hi - mini_data_w/2)
        cy = np.clip(cy, y_lo + mini_data_h/2, y_hi - mini_data_h/2)
        return float(cx), float(cy)

    def find_position(x_lo, x_hi, y_lo, y_hi):
        box_w = x_hi - x_lo; box_h = y_hi - y_lo
        # 5x5 grid — more options
        for fy in [0.70, 0.50, 0.30, 0.82, 0.18]:
            for fx in [0.50, 0.25, 0.75, 0.12, 0.88]:
                cx = x_lo + box_w * fx
                cy = y_lo + box_h * fy
                cx, cy = clamp(cx, cy, x_lo, x_hi, y_lo, y_hi)
                if not overlaps(cx, cy):
                    return cx, cy
        # If all positions overlap: place at the least-overlapping spot inside the box
        best_cx, best_cy, best_score = (x_lo+x_hi)/2, (y_lo+y_hi)/2*0.65, 1e18
        for fy in np.linspace(0.15, 0.85, 8):
            for fx in np.linspace(0.10, 0.90, 8):
                cx = x_lo + box_w * fx
                cy = y_lo + box_h * fy
                cx, cy = clamp(cx, cy, x_lo, x_hi, y_lo, y_hi)
                score = sum(
                    max(0, (mini_data_w+pw)/2 - abs(cx-px2)) * max(0, (mini_data_h+ph)/2 - abs(cy-py2))
                    for (px2, py2, pw, ph) in placed
                )
                if score < best_score:
                    best_score, best_cx, best_cy = score, cx, cy
        return best_cx, best_cy

    # Draw the mini plots
    for lid in uniq_lids:
        mid = medoid_by_leaf.get(int(lid))
        if mid is None: continue
        found = np.where(sample_ids_arr == mid)[0]
        if found.size == 0: continue
        pos = int(found[0])
        col = color_map[lid]
        cname = cluster_names.get(int(lid), f"leaf{int(lid)}")
        if int(lid) not in cluster_boxes: continue
        x_lo, x_hi, y_lo, y_hi = cluster_boxes[int(lid)]

        plot_x, plot_y = find_position(x_lo, x_hi, y_lo, y_hi)
        placed.append((plot_x, plot_y, mini_data_w, mini_data_h))

        series_list = [np.asarray(medoid_series_dict[k][pos], dtype=float) for k in series_names]
        mini_colors = ["#1f77b4", "#d62728"] if len(series_list) >= 2 else [col]
        img = make_mini_timeseries_image(
            t=t_series, series_list=series_list, labels=series_names,
            colors=mini_colors, figsize=(3.5, 2.5), dpi=150)

        ab = AnnotationBbox(
            OffsetImage(img, zoom=fixed_zoom),
            (plot_x, plot_y),
            xycoords="data", boxcoords="data",
            frameon=True, pad=0.3,
            bboxprops=dict(edgecolor=col, linewidth=2.0),
            zorder=5,
        )
        ax.add_artist(ab)

        ax.text(plot_x, plot_y, cname,
                fontsize=12, weight="bold", color=col, zorder=10,
                ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor=col, alpha=0.88, linewidth=1.6))

    # Large axis fonts
    ax.set_title(f"Scatter with Cluster Medoids ({x_col} vs {y_col})", fontsize=20)
    ax.set_xlabel(str(x_col), fontsize=20)
    ax.set_ylabel(str(y_col), fontsize=20)
    ax.tick_params(labelsize=18)
    ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
    if not hide_legend:
        ax.legend(title="Cluster", fontsize=12, title_fontsize=13,
                  frameon=True, markerscale=1.6, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, fname), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {os.path.join(out_dir, fname)}")

# ===================== NUMBERLINES =====================
def plot_numberlines_from_df(X, out_path, max_params=8, layout_cols=2, dpi=240, show_iqr=True):
    import math
    rng = np.random.default_rng(42)
    cols = list(X.columns[:max_params]) if max_params else list(X.columns)
    n = len(cols); rows = math.ceil(n / layout_cols) if layout_cols else 1
    mins = X[cols].min(axis=0).astype(float); maxs = X[cols].max(axis=0).astype(float)
    for c in cols:
        if mins[c] == maxs[c]:
            dv = 1.0 if mins[c] == 0 else abs(mins[c]) * 0.1
            mins[c] -= dv; maxs[c] += dv
        span = maxs[c] - mins[c]; mins[c] -= span * 0.05; maxs[c] += span * 0.05
    fig, axes = plt.subplots(rows, layout_cols, figsize=(10, 2.4 * rows + 1.4), constrained_layout=True)
    axes = np.array(axes).flatten() if isinstance(axes, np.ndarray) else np.array([axes])
    for k, c in enumerate(cols):
        ax = axes[k]; v = X[c].astype(float).to_numpy(); lo, hi = float(mins[c]), float(maxs[c])
        ax.spines["left"].visible = False; ax.spines["right"].visible = False; ax.yaxis.set_visible(False)
        ax.grid(True, axis="x", alpha=0.25, linestyle="--", linewidth=0.6)
        ax.hlines(0, lo, hi, linewidth=2)
        if show_iqr and v.size:
            q1, q3 = np.quantile(v, [0.25, 0.75]); ax.axvspan(q1, q3, ymin=0.36, ymax=0.64, alpha=0.22)
        if v.size:
            ax.vlines(float(np.median(v)), -0.22, 0.22, linewidth=1.6)
            jitter = (rng.random(len(v)) - 0.5) * 0.16
            ax.scatter(v, jitter, s=18, alpha=0.9, edgecolors="none")
            ax.plot([float(np.mean(v))], [0], marker="o", markersize=7)
        ax.text(lo, -0.46, f"{lo:.4g}", ha="left", va="top", fontsize=8)
        ax.text(hi, -0.46, f"{hi:.4g}", ha="right", va="top", fontsize=8)
        ax.set_xlabel(str(c), fontsize=10); ax.set_ylim(-0.6, 0.6); ax.set_xlim(lo, hi)
        ax.add_patch(plt.Rectangle((lo, -0.5), hi - lo, 1.0, fill=False, linewidth=0.8, alpha=0.9))
    for r in range(n, rows * layout_cols): axes[r].axis("off")
    fig.savefig(out_path, dpi=dpi); plt.close(fig); print(f"[saved] {out_path}")

def plot_numberlines_by_cluster(X, leaf_ids, out_dir, cluster_names=None, max_params=8, layout_cols=2):
    outp = os.path.join(out_dir, "numberlines_by_cluster"); os.makedirs(outp, exist_ok=True)
    lids = np.asarray(leaf_ids).astype(int)
    ordered = sorted(np.unique(lids),
                     key=lambda lid: _cluster_sort_key(cluster_names.get(int(lid), f"leaf{int(lid)}"))) \
              if cluster_names else sorted(np.unique(lids).tolist())
    for lid in ordered:
        idxs = np.where(lids == int(lid))[0]
        if idxs.size == 0: continue
        cname = cluster_names.get(int(lid), f"leaf{int(lid)}") if cluster_names else f"leaf{int(lid)}"
        plot_numberlines_from_df(X.iloc[idxs].copy(),
                                 os.path.join(outp, f"leaf_{int(lid)}_{cname}_numberlines.png"),
                                 max_params=max_params, layout_cols=layout_cols)

# ===================== RULES LOG =====================
def log_rules_table_to_txt(rules_df, leaf_ids, cluster_names, X_df, out_path):
    lids_arr = np.asarray(leaf_ids).astype(int)
    sizes = sorted([(lid, int(np.sum(lids_arr == lid))) for lid in np.unique(lids_arr)], key=lambda x: -x[1])
    sep = "=" * 60; thin = "-" * 60
    lines = [sep, "CLUSTER RULES LOG", sep,
             f"Total clusters : {len(sizes)}", f"Total samples  : {len(lids_arr)}", sep]
    for lid, sz in sizes:
        cname = cluster_names.get(int(lid), f"leaf{lid}")
        idxs  = np.where(lids_arr == int(lid))[0]
        lines += ["", f"{cname}  (leaf_id={lid}, n={sz})", thin]
        all_bounds = {}
        if rules_df is not None and {"leaf_id", "path_text"} <= set(rules_df.columns):
            for txt in rules_df[rules_df["leaf_id"].astype(int) == int(lid)]["path_text"].astype(str):
                for name, bd in parse_constraints_from_path_text(txt).items():
                    cur = all_bounds.get(name, {"low": -np.inf, "low_inc": False, "high": np.inf, "high_inc": False})
                    if bd["low"] > cur["low"] or (bd["low"] == cur["low"] and bd["low_inc"] and not cur["low_inc"]):
                        cur["low"], cur["low_inc"] = bd["low"], bd["low_inc"]
                    if bd["high"] < cur["high"] or (bd["high"] == cur["high"] and bd["high_inc"] and not cur["high_inc"]):
                        cur["high"], cur["high_inc"] = bd["high"], bd["high_inc"]
                    all_bounds[name] = cur
        rules_block = format_constraints_compact(all_bounds, max_items=999)
        lines.append("Rules")
        lines += rules_block.splitlines() if rules_block.strip() else ["(no rules)"]
        lines += ["", "Parameters  (min / median / max)"]
        if X_df is not None and len(idxs) > 0:
            X_sub = X_df.iloc[idxs]
            col_w = max(len(str(c)) for c in X_sub.columns) + 2
            for col in X_sub.columns:
                v = X_sub[col].astype(float)
                lines.append(f"  {str(col):<{col_w}}  {v.min():.6g}  /  {float(np.median(v)):.6g}  /  {v.max():.6g}")
        else:
            lines.append("  (not available)")
        lines.append(sep)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[saved] {out_path}")

# ===================== EXCEL LOG =====================
def log_dtw_reorder_to_excel(dist_df, leaf_ids, rules_df=None, out_path="dtw_reordered_log.xlsx"):
    uniq = np.unique(leaf_ids)
    clusters_raw = [list(np.where(leaf_ids == lid)[0]) for lid in uniq]
    order = np.argsort([-len(c) for c in clusters_raw])
    ordered_clusters = [sorted(clusters_raw[i]) for i in order]
    ordered_labels = [dist_df.index[s] for cl in ordered_clusters for s in cl]
    D = dist_df.loc[ordered_labels, ordered_labels]
    engine = "xlsxwriter"
    try: import xlsxwriter  # noqa
    except Exception: engine = "openpyxl"
    with pd.ExcelWriter(out_path, engine=engine) as writer:
        pd.DataFrame([{"cluster_id": f"C{k}", "size": len(cl),
                       "members": ",".join(str(dist_df.index[z]) for z in cl)}
                      for k, cl in enumerate(ordered_clusters, 1)]
                    ).to_excel(writer, index=False, sheet_name="clusters")
        def _intra_mean(df, idxs):
            if len(idxs) <= 1: return 0.0
            sub = df.values[np.ix_(idxs, idxs)]
            triu = sub[np.triu_indices_from(sub, k=1)]
            return float(np.mean(triu)) if triu.size else 0.0
        pd.DataFrame([{"cluster_id": f"C{k}", "size": len(cl), "intra_mean": _intra_mean(dist_df, cl)}
                      for k, cl in enumerate(ordered_clusters, 1)]
                    ).to_excel(writer, index=False, sheet_name="cluster_stats")
        smp = pd.DataFrame({"sample_id": dist_df.index, "leaf_id": leaf_ids})
        if rules_df is not None:
            if "path_constraints" in rules_df.columns:
                rule_txt = rules_df["path_constraints"].astype(str)
            elif "path_text" in rules_df.columns:
                rule_txt = rules_df["path_text"].astype(str).map(
                    lambda s: format_constraints_compact(parse_constraints_from_path_text(s), max_items=999))
            else:
                rule_txt = None
            if rule_txt is not None:
                smp = smp.merge(pd.DataFrame({"sample_id": rules_df["sample_id"], "rule_short": rule_txt}),
                                on="sample_id", how="left")
        smp.to_excel(writer, index=False, sheet_name="samples")
        pd.DataFrame({"ordered_labels": ordered_labels}).to_excel(writer, index=False, sheet_name="order")
        D.round(2).to_excel(writer, sheet_name="dtw_reordered", index=True)
        if engine == "xlsxwriter":
            wb, ws = writer.book, writer.sheets["dtw_reordered"]
            n = D.shape[0]; s_r, s_c = 1, 1; e_r, e_c = s_r + n - 1, s_c + n - 1
            ws.conditional_format(s_r, s_c, e_r, e_c, {"type": "3_color_scale",
                "min_color": "#1f3b4d", "mid_color": "#2f8fab", "max_color": "#f1e05a"})
            border_fmt = wb.add_format({"top": 2, "bottom": 2, "left": 2, "right": 2})
            cur = 0
            for cl in ordered_clusters:
                sz = len(cl); r0, c0 = s_r + cur, s_c + cur; r1, c1 = r0 + sz - 1, c0 + sz - 1
                ws.conditional_format(r0, c0, r1, c1, {"type": "no_errors", "format": border_fmt})
                cur += sz
            ws.set_column(0, 0, 12)
            ws.set_column(s_c, e_c, 6, wb.add_format({"num_format": "0.00"}))
    print(f"[saved] {out_path}")
    return ordered_labels, ordered_clusters, D

# ===================== DATA LOADER =====================
def _drop_indexish(df):
    return df.drop(columns=[c for c in df.columns if str(c).lower().startswith("unnamed")], errors="ignore")

def _read_any(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pkl", ".pickle"): df = pd.read_pickle(path)
    elif ext == ".csv":            df = pd.read_csv(path)
    elif ext == ".parquet":        df = pd.read_parquet(path)
    else: raise ValueError(f"Unsupported: {ext}")
    return _drop_indexish(df)

def _extract_timeseries_matrix(dfo, n_expected):
    df = dfo.copy()
    idx_like = [c for c in list(df.columns) if str(c).strip().lower() in ("run","sample_id","id","index")]
    if idx_like:
        c0 = idx_like[0]
        try:
            if len(np.unique(df[c0].values)) == len(df): df = df.set_index(c0, drop=True)
        except Exception: pass
        df = df.drop(columns=idx_like, errors="ignore")
    floatable = []
    for c in df.columns:
        try: float(c); floatable.append(c)
        except Exception: continue
    if floatable:
        t = np.array([float(c) for c in floatable]); df = df[floatable].copy(); df.columns = t
    else:
        T = df.shape[1]; t = TIME_START + np.arange(T, dtype=float) * TIME_STEP; df.columns = t
    if df.shape[0] != n_expected:
        raise ValueError(f"Row mismatch: params N={n_expected}, table N={df.shape[0]}")
    return df.to_numpy(dtype=float), t

def load_from_tables(params_csv, features, df_paths):
    dfp = _drop_indexish(pd.read_csv(params_csv))
    if features is None:
        num = dfp.select_dtypes(include=[np.number]).columns.tolist()
        X = dfp[num].copy()
    else:
        X = dfp[list(features)].copy()
    N = len(X); axis_names = list(df_paths.keys()); Y_list = []; t_common = None
    for ax in axis_names:
        Y_axis, t_axis = _extract_timeseries_matrix(_drop_indexish(_read_any(df_paths[ax])), N)
        if t_common is None: t_common = t_axis
        elif len(t_axis) != len(t_common): raise ValueError(f"T mismatch: {ax}")
        Y_list.append(Y_axis)
    Y_mv = np.stack(Y_list, axis=1); X.index = np.arange(N)
    print(f"[load] N={N}, A={len(axis_names)}, T={len(t_common)}, features={list(X.columns)}")
    return X, Y_mv, t_common, axis_names, None

# ===================== EXTRA PLOTS =====================
def plot_dtw_reordered_heatmap(dist_df, leaf_ids, out_dir, fname="dtw_reordered_heatmap.png"):
    uniq = np.unique(leaf_ids)
    clusters_raw = [list(np.where(leaf_ids == lid)[0]) for lid in uniq]
    order = np.argsort([-len(c) for c in clusters_raw])
    ordered_clusters = [sorted(clusters_raw[i]) for i in order]
    labels = [s for cl in ordered_clusters for s in cl]
    D = dist_df.values[np.ix_(labels, labels)]
    plt.figure(figsize=(7, 6.5))
    plt.imshow(D, aspect='auto', interpolation='nearest')
    plt.colorbar(label="DTW distance")
    plt.title("DTW distance heatmap (cluster ordered)")
    cur = 0
    for cl in ordered_clusters:
        plt.gca().add_patch(plt.Rectangle((cur-0.5, cur-0.5), len(cl), len(cl), fill=False, linewidth=1.2))
        cur += len(cl)
    plt.xticks([]); plt.yticks([])
    path = os.path.join(out_dir, fname)
    plt.tight_layout(); plt.savefig(path, dpi=220); plt.close()
    print(f"[saved] {path}")

def plot_cluster_medoids_2x1(
    Y_primary, Y_secondary, t, leaf_ids, medoid_by_leaf, X_df, out_dir,
    cluster_names=None, sample_ids=None, normalize_series=False,
    primary_label="ART", secondary_label="PRT",
    title_fontsize=22, axis_label_fontsize=20, tick_fontsize=16,
    line_width=2.8, ylims_primary=None, ylims_secondary=None,
):
    outp = os.path.join(out_dir, "medoid_plots"); os.makedirs(outp, exist_ok=True)
    def _mm(x):
        x = np.asarray(x, dtype=float); mn, mx = np.min(x), np.max(x)
        return (x - mn) / (mx - mn if mx > mn else 1.0)
    lids = np.unique(np.asarray(leaf_ids).astype(int)); sample_ids = np.asarray(sample_ids)
    for lid in lids:
        mid = medoid_by_leaf.get(int(lid))
        if mid is None: continue
        found = np.where(sample_ids == mid)[0]
        if found.size == 0: continue
        pos = int(found[0])
        y1 = np.asarray(Y_primary[pos], dtype=float); y2 = np.asarray(Y_secondary[pos], dtype=float)
        if normalize_series: y1 = _mm(y1); y2 = _mm(y2)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), constrained_layout=True)
        cname = cluster_names.get(int(lid), f"leaf {int(lid)}") if cluster_names else f"leaf {int(lid)}"
        ax1.plot(t, y1, linewidth=line_width)
        ax1.set_title(f"{cname} — medoid sample={mid}", fontsize=title_fontsize, pad=10)
        ax1.set_ylabel(primary_label, fontsize=axis_label_fontsize)
        if ylims_primary is not None: ax1.set_ylim(*ylims_primary)
        ax1.grid(True, which="both", alpha=0.22, linestyle="--", linewidth=0.6)
        ax1.tick_params(labelbottom=False, labelsize=tick_fontsize)
        ax2.plot(t, y2, linewidth=line_width)
        ax2.set_ylabel(secondary_label, fontsize=axis_label_fontsize)
        ax2.set_xlabel("Time", fontsize=axis_label_fontsize)
        if ylims_secondary is not None: ax2.set_ylim(*ylims_secondary)
        ax2.grid(True, which="both", alpha=0.22, linestyle="--", linewidth=0.6)
        ax2.tick_params(labelsize=tick_fontsize)
        suffix = "_norm" if normalize_series else "_real"
        fpath = os.path.join(outp, f"leaf_{int(lid)}_medoid_{mid}{suffix}.png")
        fig.savefig(fpath, dpi=200, bbox_inches="tight"); plt.close(fig); print(f"[saved] {fpath}")

# ===================== MAIN =====================
def _run_one(X, X_dtw, Y_mv_raw_dtw, Y_mv_raw_full, t_full,
             axis_names_dtw, axis_names_full, sample_labels, agg_mode):
    """Runs the full pipeline for a single aggregation mode."""
    out_dir = OUT_DIR + f"_{agg_mode}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}\n[agg_mode={agg_mode}] OUT_DIR={out_dir}\n{'='*60}")

    Y_mv_dtw = normalize_outputs(Y_mv_raw_dtw, Y_NORM_MODE)
    if Y_mv_dtw.shape[1] == 1:
        dist_df = dtw_pairwise_1d(Y_mv_dtw[:, 0, :], labels=sample_labels)
        axis_dtws = {str(axis_names_dtw[0]).upper(): dist_df}
    else:
        dist_df, axis_dtws = dtw_pairwise_multi_stage2(
            Y_mv_dtw, axis_names=axis_names_dtw, return_axis_dtws=True,
            row_norm="none", labels=sample_labels)

    # per agg_mode: the /A division is already applied inside dtw_pairwise_multi,
    # for "sum" undo it (multiply by A)
    A = Y_mv_dtw.shape[1]
    if agg_mode == "sum" and A > 1:
        dist_df = dist_df * A
        axis_dtws = {k: v * A for k, v in axis_dtws.items()}


def main():
    X_dtw, Y_mv_raw_dtw, t_dtw, axis_names_dtw, _ = load_from_tables(PARAMS_CSV, FEATURES, DF_TABLES_DTW)
    X_full, Y_mv_raw_full, t_full, axis_names_full, _ = load_from_tables(PARAMS_CSV, FEATURES, DF_TABLES_FULL)
    assert list(axis_names_dtw) == list(axis_names_full)
    assert X_dtw.shape[0] == X_full.shape[0]
    X = X_dtw.copy(); sample_labels = X.index.to_numpy()
    print(f"[flow] {len(sample_labels)} runs | DTW norm: {Y_NORM_MODE} | plots: RAW")

    for agg_mode in DTW_AGG_MODES:
        run_pipeline(X, X_dtw, Y_mv_raw_dtw, Y_mv_raw_full, t_full,
                     axis_names_dtw, axis_names_full, sample_labels, agg_mode)


def run_pipeline(X, X_dtw, Y_mv_raw_dtw, Y_mv_raw_full, t_full,
                 axis_names_dtw, axis_names_full, sample_labels, agg_mode):
    out_dir = OUT_DIR + f"_{agg_mode}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'='*60}\n[agg_mode={agg_mode}] OUT_DIR={out_dir}\n{'='*60}")

    Y_mv_dtw = normalize_outputs(Y_mv_raw_dtw, Y_NORM_MODE)
    if Y_mv_dtw.shape[1] == 1:
        dist_df = dtw_pairwise_1d(Y_mv_dtw[:, 0, :], labels=sample_labels)
        axis_dtws = {str(axis_names_dtw[0]).upper(): dist_df}
    else:
        dist_df, axis_dtws = dtw_pairwise_multi_stage2(
            Y_mv_dtw, axis_names=axis_names_dtw, return_axis_dtws=True,
            row_norm="none", labels=sample_labels)

    # sum mode: the /A division was applied inside dtw_pairwise_multi, undo it
    A = Y_mv_dtw.shape[1]
    if agg_mode == "sum" and A > 1:
        dist_df = pd.DataFrame(dist_df.values * A, index=dist_df.index, columns=dist_df.columns)
        axis_dtws = {k: pd.DataFrame(v.values * A, index=v.index, columns=v.columns)
                     for k, v in axis_dtws.items()}

    tree = TreeForecast(
        target_type='multi', max_features=None, max_target=1, max_depth=4,
        min_samples_leaf=30, min_samples_split=30, split_style='custom',
        target_diff=False, lambda_decay=0.5, obj_weights=np.array([1.0, 0.1, 0.1]), verbose=False)
    print("[info] Fitting tree...")
    tree.fit(X, dist_df)

    print_and_save_splits(tree, list(X.columns), out_dir, save=SAVE_SPLITS_CSV)
    rules_df, leaf_ids = per_sample_rules(tree, X, out_dir, max_depth=tree.max_depth,
                                          save=SAVE_PER_SAMPLE_RULES_CSV)
    medoid_by_leaf, medoid_summary_df = compute_cluster_medoids(dist_df, leaf_ids)
    cluster_names = make_cluster_names(leaf_ids)
    if not medoid_summary_df.empty:
        medoid_summary_df["cluster_name"] = medoid_summary_df["leaf_id"].map(cluster_names)
    save_medoid_summary_csv(medoid_summary_df, cluster_names, os.path.join(out_dir, "cluster_medoids.csv"))

    try:
        feats = (FEATURES[0], FEATURES[1]) if isinstance(FEATURES, (list, tuple)) and len(FEATURES) >= 2 else None
        plot_feature_scatter_with_cluster_labels(
            X_df=X, leaf_ids=leaf_ids, cluster_names=cluster_names, features=feats,
            out_dir=out_dir, fname="cluster_scatter_labels.png",
            point_size=160, text_size=16, y_text_offset_frac=0.016, hide_legend=False)
    except Exception as e:
        print("[warn] scatter labels:", e)

    axis_names = axis_names_full
    Y_mv_full_raw = Y_mv_raw_full
    Y_mv_full_std = normalize_outputs(Y_mv_raw_full, "standardize")

    if Y_mv_full_raw.shape[1] >= 2:
        name_to_idx = {name.upper(): i for i, name in enumerate(axis_names)}
        i_art = name_to_idx.get("ART", 0)
        i_prt = name_to_idx.get("PRT", 1 if Y_mv_full_raw.shape[1] > 1 else 0)
        Y_art_raw = Y_mv_full_raw[:, i_art, :]; Y_prt_raw = Y_mv_full_raw[:, i_prt, :]
        Y_art_std = Y_mv_full_std[:, i_art, :]; Y_prt_std = Y_mv_full_std[:, i_prt, :]

        feats = (FEATURES[0], FEATURES[1]) if isinstance(FEATURES, (list, tuple)) and len(FEATURES) >= 2 else None

        try:
            plot_scatter_medoids(
                X_df=X, leaf_ids=leaf_ids, cluster_names=cluster_names,
                medoid_by_leaf=medoid_by_leaf, sample_ids=sample_labels, t_series=t_full,
                medoid_series_dict={"ART": Y_art_raw, "PRT": Y_prt_raw},
                series_names=["ART", "PRT"], out_dir=out_dir, rules_df=rules_df,
                fname="scatter_medoids.png", features=feats,
                point_size=120, medoid_point_size=280, figsize=(22, 18), zoom=0.55)
        except Exception as e:
            print("[warn] scatter medoids:", e)

        ylims_art_raw = compute_global_ylim(Y_art_raw); ylims_prt_raw = compute_global_ylim(Y_prt_raw)
        ylims_art_std = compute_global_ylim(Y_art_std); ylims_prt_std = compute_global_ylim(Y_prt_std)

        for Y1, Y2, d, lbl1, lbl2, yl1, yl2 in [
            (Y_art_raw, Y_prt_raw, "plots_real",   "ART",           "PRT",           ylims_art_raw, ylims_prt_raw),
            (Y_art_std, Y_prt_std, "plots_zscore", "ART (z-score)", "PRT (z-score)", ylims_art_std, ylims_prt_std),
        ]:
            plot_per_leaf_series_2x1(
                Y_primary=Y1, Y_secondary=Y2, t=t_full,
                leaf_ids=leaf_ids, rules_df=rules_df,
                out_dir=os.path.join(out_dir, d), normalize_series=False,
                primary_label=lbl1, secondary_label=lbl2,
                cluster_names=cluster_names, medoid_by_leaf=medoid_by_leaf,
                X_df=X, sample_ids=sample_labels, ylims_primary=yl1, ylims_secondary=yl2)
            plot_cluster_medoids_2x1(
                Y_primary=Y1, Y_secondary=Y2, t=t_full,
                leaf_ids=leaf_ids, medoid_by_leaf=medoid_by_leaf, X_df=X,
                out_dir=os.path.join(out_dir, d),
                cluster_names=cluster_names, sample_ids=sample_labels,
                normalize_series=False, primary_label=lbl1, secondary_label=lbl2,
                ylims_primary=yl1, ylims_secondary=yl2)
    else:
        Y_axis_raw = Y_mv_full_raw[:, 0, :]; Y_axis_std = Y_mv_full_std[:, 0, :]
        axname = axis_names[0]
        for Y1, d, lbl, yl in [
            (Y_axis_raw, "plots_real",   axname,                compute_global_ylim(Y_axis_raw)),
            (Y_axis_std, "plots_zscore", f"{axname} (z-score)", compute_global_ylim(Y_axis_std)),
        ]:
            plot_per_leaf_series_2x1(
                Y_primary=Y1, Y_secondary=Y1, t=t_full,
                leaf_ids=leaf_ids, rules_df=rules_df,
                out_dir=os.path.join(out_dir, d), normalize_series=False,
                primary_label=lbl, secondary_label=lbl,
                cluster_names=cluster_names, medoid_by_leaf=medoid_by_leaf,
                X_df=X, sample_ids=sample_labels, ylims_primary=yl, ylims_secondary=yl)
            plot_cluster_medoids_2x1(
                Y_primary=Y1, Y_secondary=Y1, t=t_full,
                leaf_ids=leaf_ids, medoid_by_leaf=medoid_by_leaf, X_df=X,
                out_dir=os.path.join(out_dir, d),
                cluster_names=cluster_names, sample_ids=sample_labels,
                normalize_series=False, primary_label=lbl, secondary_label=lbl,
                ylims_primary=yl, ylims_secondary=yl)

    log_dtw_reorder_to_excel(dist_df, leaf_ids, rules_df,
                             out_path=os.path.join(out_dir, "dtw_reordered_log.xlsx"))
    for ax_name, D_ax in axis_dtws.items():
        log_dtw_reorder_to_excel(D_ax, leaf_ids, rules_df,
                                 out_path=os.path.join(out_dir, f"dtw_{ax_name}_1d.xlsx"))
    try:
        plot_dtw_reordered_heatmap(dist_df, leaf_ids, out_dir)
    except Exception as e:
        print("[warn] heatmap:", e)

    log_rules_table_to_txt(rules_df=rules_df, leaf_ids=leaf_ids, cluster_names=cluster_names,
                           X_df=X, out_path=os.path.join(out_dir, "cluster_rules_table.txt"))


if __name__ == "__main__":
    main()
