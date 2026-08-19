

import os
import re
import difflib
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless safety

# -------------------- FIXED SETTINGS --------------------
N_SAMPLES        = 1000
TIME_START       = 0.0
TIME_END         = 100.0
DT               = 0.125                     # Simulation step
DTW_TARGET_DT    = 1.0                      
DOWNSAMPLE_EVERY = 1                        
SAVE_WIDE_CSV    = True                      # Wide csv for Stage-2 compatibility
SAVE_LONG_CSV    = True                      # Long format csv 

MODEL_PATH = r"C:\Users\ASUS\OneDrive\Desktop\temp_v2.mdl"
OUT_DIR    = r"C:\Users\ASUS\Desktop\teacupmulti_0605"

TARGET_OUTPUTS_USER = ["Actual Room Temperature", "Perceived Room Temperature"]

BOUNDS_USER = {
    "Temperature Adjustment Delay": (1, 21, "float"),
    "Perception Delay": (1, 21, "float"),
}


SAVE_SCALED = True

# -------------------- HELPER FUNCTIONS --------------------
def ensure_dir(p: str) -> str:
    Path(p).mkdir(parents=True, exist_ok=True)
    return p

def _canonical(s: str) -> str:
    """For easy comparison: lowercase, drop non-alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", s.lower())

def lhs_param_table(bounds: dict, n: int, seed: int = 0) -> pd.DataFrame:
    """Simple Latin Hypercube Sampling (equal-interval permutation).
    bounds values can be (low, high, kind) or (low, high) tuples.
    kind: 'float' | 'int'
    """
    if not bounds:
        raise ValueError("LHS: bounds is empty. At least one parameter is required.")
    rng = np.random.default_rng(seed)
    names = list(bounds.keys())
    U = np.zeros((n, len(names)))
    edges = np.linspace(0, 1, n + 1)
    for j, name in enumerate(names):
        v = bounds[name]
        if len(v) == 2:
            low, high, kind = v[0], v[1], "float"
        else:
            low, high, kind = v[0], v[1], v[2]
        u = rng.uniform(edges[:-1], edges[1:])  # [i/n, (i+1)/n) interval
        rng.shuffle(u)
        x = low + u * (high - low)
        if kind == "int":
            x = np.rint(x).astype(int)
        U[:, j] = x
    return pd.DataFrame(U, columns=names)


def scale_series_minmax(arr: np.ndarray) -> np.ndarray:
    """
    Row-wise min-max normalization (into 0-1) for each time series.
    arr shape: (N, T)
    Equivalent to normalize_outputs('global') in World3 stage-1, but
    here each series is scaled by its own min/max.
    """
    A = np.asarray(arr, dtype=float).copy()
    mn = A.min(axis=1, keepdims=True)
    mx = A.max(axis=1, keepdims=True)
    span = np.where((mx - mn) == 0.0, 1.0, (mx - mn))
    return (A - mn) / span


def load_model_from_mdl_safe(mdl_path: str, out_dir: str):
    """Translate the Vensim .mdl file with PySD and return the model."""
    import pysd
    mdl_abs = str(Path(mdl_path).resolve())
    if not mdl_abs.lower().endswith(".mdl"):
        raise ValueError(f"Model file must have a .mdl extension: {mdl_abs}")
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    py_out = str(out_dir_p / "translated_seir_model.py")
    # clean up the old translation
    try:
        Path(py_out).unlink(missing_ok=True)
        pycache = out_dir_p / "__pycache__"
        if pycache.exists():
            for f in pycache.iterdir():
                try:
                    f.unlink()
                except:
                    pass
    except:
        pass
    model = pysd.read_vensim(mdl_abs, output_file=py_out, encoding="utf-8")
    return model

def build_name_index(model, out_dir: str):
    """Extract the Real Name / Py Name mapping and canonical indices from model.doc."""
    doc = model.doc.copy()
    # write the documentation to OUT_DIR so you can inspect what is what
    doc.to_csv(Path(out_dir) / "model_doc.csv", index=False, encoding="utf-8-sig")
    py_names = list(doc["Py Name"].astype(str))
    real_names = list(doc["Real Name"].astype(str))
    canon_to_py = {}
    for rn, pn in zip(real_names, py_names):
        canon_to_py[_canonical(rn)] = pn
        canon_to_py[_canonical(pn)] = pn
        canon_to_py[_canonical(pn.replace("_", ""))] = pn
    return doc, py_names, real_names, canon_to_py

def resolve_to_model_py_names(model, out_dir: str, user_names):
    """Resolve user keys to the model's actual Py Names (flexible)."""
    _, py_names, real_names, canon = build_name_index(model, out_dir)
    resolved = {}
    missing = []
    for name in user_names:
        # 1) Direct match?
        if name in py_names:
            resolved[name] = name
            continue
        # 2) Canonical match
        key = _canonical(name)
        if key in canon:
            resolved[name] = canon[key]
            continue
        # 3) Close match (Py Names)
        cand = difflib.get_close_matches(name, py_names, n=1, cutoff=0.6)
        if not cand:
            # Also try Real Names
            cand = difflib.get_close_matches(name, real_names, n=1, cutoff=0.6)
            if cand:
                idx = real_names.index(cand[0])
                resolved[name] = py_names[idx]
                continue
        if cand:
            resolved[name] = cand[0]
        else:
            missing.append(name)
    return resolved, missing

# -------------------- MAIN FLOW --------------------
def main():
    OUT = ensure_dir(OUT_DIR)

    print("1) Loading model...")
    model = load_model_from_mdl_safe(MODEL_PATH, OUT)
    print("   Model loaded. (model_doc.csv written to OUT_DIR)")

    print("0) Matching parameter/output names...")
    # Match target and bound keys together
    user_keys_all = list(BOUNDS_USER.keys()) + list(TARGET_OUTPUTS_USER)
    name_map, _ = resolve_to_model_py_names(model, OUT, user_keys_all)

    # targets are critical: exit early if even one is missing
    missing_targets = [t for t in TARGET_OUTPUTS_USER if t not in name_map]
    if missing_targets:
        print("Unmatched target output(s):", missing_targets)
        raise SystemExit(1)

    # bounds: convert to the model's Py Names and FILL
    bounds_py = {}
    for k, (lo, hi, kind) in BOUNDS_USER.items():
        if k not in name_map:
            print(f"Warning: '{k}' did not match, skipping.")
            continue
        pyk = name_map[k]
        bounds_py[pyk] = (lo, hi, kind)

    if not bounds_py:
        raise ValueError(
            "No bound name matched the model; params.csv would remain empty.\n"
            "Check the correct Py Names in OUT_DIR\\model_doc.csv."
        )

    targets_py = [name_map[t] for t in TARGET_OUTPUTS_USER]

    print("   Name mapping complete. Examples:")
    for k in list(BOUNDS_USER.keys())[:5]:
        nk = name_map.get(k, "—")
        print(f"     {k:20s} ->  {nk}")

    # 2) LHS combinations
    print("2) Preparing LHS combinations...")
    grid_df = lhs_param_table(bounds_py, n=N_SAMPLES, seed=0)

    rng_year = np.random.default_rng(42)
    year_keys_all = list(YEAR_BOUNDS_USER.keys()) + list(YEAR_CHOICES_USER.keys())
    if year_keys_all:
        year_name_map, _ = resolve_to_model_py_names(model, OUT, year_keys_all)
        if LHS_FOR_YEARS:
            # int sampling via LHS
            year_bounds_py = {}
            for k, v in YEAR_BOUNDS_USER.items():
                py = year_name_map.get(k)
                if py:
                    year_bounds_py[py] = v
            if year_bounds_py:
                year_df = lhs_param_table(year_bounds_py, n=N_SAMPLES, seed=1)
                for col in year_df.columns:
                    grid_df[col] = year_df[col].values
        else:
            # Uniform choice
            for k, choices in YEAR_CHOICES_USER.items():
                py = year_name_map.get(k)
                if py:
                    grid_df[py] = rng_year.choice(choices, size=N_SAMPLES, replace=True)

    print(f"   Number of combinations: {len(grid_df)} | Parameters: {list(grid_df.columns)}")

    # 3) Simulations
    print("3) Simulations...")

    # DTW downsample ratio
    if DT <= 0:
        raise ValueError("DT must be > 0.")
    dtw_factor = max(1, int(round(DTW_TARGET_DT / DT)))
    effective_dtw_dt = DT * dtw_factor
    if not np.isclose(effective_dtw_dt, DTW_TARGET_DT, atol=1e-9):
        print(f"Note: DT*factor = {effective_dtw_dt} (target {DTW_TARGET_DT}). Using the nearest whole step.")

    series_full = {name: [] for name in targets_py}    # (N, T_full)
    series_dtw  = {name: [] for name in targets_py}    # (N, T_dtw)

    ok_rows, t_ref_full, t_ref_dtw = [], None, None
    timestamps = np.arange(TIME_START, TIME_END + DT, DT)

    long_rows_full = []   # (run_id, time, var, value)
    long_rows_dtw  = []

    for idx, row in grid_df.iterrows():
        print(f"\n---- Run {idx+1}/{len(grid_df)} ----")
        params = row.to_dict()
        try:
            res = model.run(
                params=params,
                return_columns=targets_py,
                return_timestamps=timestamps,
                progress=False
            )

            t_full = res.index.to_numpy()
            ys_full = {col: res[col].to_numpy() for col in targets_py}

            if DOWNSAMPLE_EVERY > 1:
                t_full = t_full[::DOWNSAMPLE_EVERY]
                for col in targets_py:
                    ys_full[col] = ys_full[col][::DOWNSAMPLE_EVERY]

            # additional dt≈1 downsample for DTW
            t_dtw = t_full[::dtw_factor]
            ys_dtw = {col: ys_full[col][::dtw_factor] for col in targets_py}

            run_id = idx + 1
            for ti, tv in enumerate(t_full):
                for col in targets_py:
                    long_rows_full.append((run_id, float(tv), col, float(ys_full[col][ti])))
            for ti, tv in enumerate(t_dtw):
                for col in targets_py:
                    long_rows_dtw.append((run_id, float(tv), col, float(ys_dtw[col][ti])))

            for col in targets_py:
                series_full[col].append(ys_full[col])
                series_dtw[col].append(ys_dtw[col])

            ok_rows.append(idx)
            if t_ref_full is None:
                t_ref_full = t_full
            if t_ref_dtw is None:
                t_ref_dtw = t_dtw

        except Exception as e:
            print(f"[WARN] run {idx} skipped: {e}")

    if not ok_rows:
        raise RuntimeError("No successful runs.")

    used_grid = grid_df.loc[ok_rows].reset_index(drop=True)

    # numpy stack
    for col in targets_py:
        series_full[col] = np.stack(series_full[col], axis=0)  # (N,T_full)
        series_dtw[col]  = np.stack(series_dtw[col],  axis=0)  # (N,T_dtw)

    params_csv = os.path.join(OUT, "params.csv")
    time_csv   = os.path.join(OUT, "time.csv")
    used_grid.to_csv(params_csv, index=False)
    pd.Series(t_ref_full, name="time").to_csv(time_csv, index=False)
    print(f"   Saved: {params_csv}")
    print(f"   Saved: {time_csv}")

    def _save_wide(user_label, fname_full, fname_dtw):
        if user_label not in name_map:
            print(f"   Note: '{user_label}' did not match; {fname_full} / {fname_dtw} will not be written.")
            return
        py = name_map[user_label]
        if py not in series_full or py not in series_dtw:
            print(f"   Note: series '{py}' not found; {fname_full} / {fname_dtw} will not be written.")
            return
        arr_full = series_full[py]
        arr_dtw  = series_dtw[py]
        if SAVE_WIDE_CSV:
            pd.DataFrame(arr_full).to_csv(os.path.join(OUT, fname_full), index=False)
            pd.DataFrame(arr_dtw).to_csv(os.path.join(OUT, fname_dtw),  index=False)
            print(f"   Saved: {os.path.join(OUT, fname_full)}")
            print(f"   Saved: {os.path.join(OUT, fname_dtw)}")

    _save_wide("Actual Room Temperature",    "series_art.csv", "series_art_dtw.csv")
    _save_wide("Perceived Room Temperature", "series_prt.csv", "series_prt_dtw.csv")

    long_cols = ["run_id", "time", "var", "value"]
    df_long_full = pd.DataFrame(long_rows_full, columns=long_cols)
    df_long_dtw  = pd.DataFrame(long_rows_dtw,  columns=long_cols)

    # Pickle
    pkl_full = os.path.join(OUT, "time_series_long.pkl")
    pkl_dtw  = os.path.join(OUT, "time_series_long_dtw.pkl")
    df_long_full.to_pickle(pkl_full)
    df_long_dtw.to_pickle(pkl_dtw)
    print(f"   DataFrame (dt={DT}) saved (pickle): {pkl_full}")
    print(f"   DataFrame (DTW, dt≈{effective_dtw_dt}) saved (pickle): {pkl_dtw}")

    # csv
    if SAVE_LONG_CSV:
        csv_full = os.path.join(OUT, "time_series_long.csv")
        csv_dtw  = os.path.join(OUT, "time_series_long_dtw.csv")
        df_long_full.to_csv(csv_full, index=False)
        df_long_dtw.to_csv(csv_dtw,  index=False)
        print(f"   CSV (dt={DT}) saved: {csv_full}")
        print(f"   CSV (DTW, dt≈{effective_dtw_dt}) saved: {csv_dtw}")

    for user_label in TARGET_OUTPUTS_USER:
        if user_label not in name_map:
            print(f"   Note: '{user_label}' did not match; DF write skipped.")
            continue
        py = name_map[user_label]

        # Full resolution DF
        df_full = pd.DataFrame(series_full[py])
        df_full.index.name = "run"
        df_full.columns = t_ref_full
        df_full_path = os.path.join(OUT, f"{user_label}_full_df.pkl")
        df_full.to_pickle(df_full_path)

        # DTW resolution DF
        df_dtw = pd.DataFrame(series_dtw[py])
        df_dtw.index.name = "run"
        df_dtw.columns = t_ref_dtw
        df_dtw_path = os.path.join(OUT, f"{user_label}_dtw_df.pkl")
        df_dtw.to_pickle(df_dtw_path)

        if SAVE_WIDE_CSV:
            df_full.to_csv(os.path.join(OUT, f"{user_label}_full_df.csv"), index=True)
            df_dtw.to_csv(os.path.join(OUT, f"{user_label}_dtw_df.csv"), index=True)

        print(f"   DF saved: {df_full_path} / {df_dtw_path}")

    if SAVE_SCALED:
        for user_label in TARGET_OUTPUTS_USER:
            if user_label not in name_map:
                continue
            py = name_map[user_label]
            if py not in series_full:
                continue
            arr_scaled_full = scale_series_minmax(series_full[py])
            arr_scaled_dtw  = scale_series_minmax(series_dtw[py])

            # Wide CSV
            if SAVE_WIDE_CSV:
                pd.DataFrame(arr_scaled_full).to_csv(
                    os.path.join(OUT, f"{user_label}_scaled_full_df.csv"), index=False
                )
                pd.DataFrame(arr_scaled_dtw).to_csv(
                    os.path.join(OUT, f"{user_label}_scaled_dtw_df.csv"), index=False
                )

            # Pickle (run x time DF)
            df_sc_full = pd.DataFrame(arr_scaled_full)
            df_sc_full.index.name = "run"
            df_sc_full.columns = t_ref_full
            df_sc_full.to_pickle(os.path.join(OUT, f"{user_label}_scaled_full_df.pkl"))

            df_sc_dtw = pd.DataFrame(arr_scaled_dtw)
            df_sc_dtw.index.name = "run"
            df_sc_dtw.columns = t_ref_dtw
            df_sc_dtw.to_pickle(os.path.join(OUT, f"{user_label}_scaled_dtw_df.pkl"))

            print(f"   Scaled output saved: {user_label}")

    print("Stage 1 finished. (Simulation dt=0.125, DTW files dt≈1, DF access: art.iloc[run, :])")

if __name__ == "__main__":
    main()
