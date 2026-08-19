

import os
import re
import difflib
from pathlib import Path
import numpy as np
import pandas as pd
import pysd
import matplotlib
matplotlib.use("Agg")
from concurrent.futures import ProcessPoolExecutor, as_completed
# =====================================================
# CONFIG
# =====================================================
MODEL_PATH = r"C:\Users\ASUS\Desktop\wrld3-03.mdl"
OUT_DIR    = r"C:\Users\ASUS\Desktop\world3_stage_1103_scenario_dt=0.125"

N_SAMPLES = 1000
TIME_START = 1900
TIME_END   = 2100
DT = 0.125
DTW_TARGET_DT = 1.0


BOUNDS_USER = {
    "industrial_output_per_capita_desired": (200, 800), #init=400
    "average_life_of_industrial_capital_2": (10, 20),#init=14
    "average_life_of_land_normal": (900, 3000),#init=1000
    "industrial_material_emissions_factor": (0.05, 0.2),#init=0.1
    "desired_completed_family_size_normal": (1.0, 5.0), #init=3.8
    "technology_development_delay": (2, 25),#init=20
}
YEAR_CHOICES = {
    "policy_year": [1975, 1995, 2015, 2020],
    "fertility_control_effectiveness_time": [1975, 1995, 2015, 2020],
    "zero_population_growth_time": [1975, 1995, 2015, 2020],
    "land_life_policy_implementation_time": [1975, 1995, 2015, 2020],
}
# target outputs (NET)
TARGET_OUTPUTS_USER = [
    "population",
    "industrial_output",
    "industrial_output_per_capita",
    "persistent_pollution",
]

# =====================================================
# UTILS
# =====================================================
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return p

def canonical(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

def lhs(bounds, n, seed=0):
    rng = np.random.default_rng(seed)
    names = list(bounds.keys())
    edges = np.linspace(0, 1, n + 1)
    X = np.zeros((n, len(names)))

    for j, k in enumerate(names):
        lo, hi = bounds[k]
        u = rng.uniform(edges[:-1], edges[1:])
        rng.shuffle(u)
        X[:, j] = lo + u * (hi - lo)

    return pd.DataFrame(X, columns=names)

def resolve_names(model):
    doc = model.doc.copy()
    doc.to_csv(os.path.join(OUT_DIR, "model_doc.csv"), index=False)

    canon_map = {}
    for _, r in doc.iterrows():
        canon_map[canonical(r["Real Name"])] = r["Py Name"]
        canon_map[canonical(r["Py Name"])] = r["Py Name"]

    def resolve(name):
        key = canonical(name)
        if key in canon_map:
            return canon_map[key]
        matches = difflib.get_close_matches(key, canon_map.keys(), n=1, cutoff=0.85)
        if matches:
            return canon_map[matches[0]]
        return None

    return resolve
def _run_one(task):
    py_model_path, params_dict, targets_py, times = task
    model = pysd.load(py_model_path)
    res = model.run(
        params=params_dict,
        return_columns=targets_py,
        return_timestamps=times,
        initial_condition="original",
        progress=False
    )
    return {v: res[v].to_numpy() for v in targets_py}

# =====================================================
# MAIN
# =====================================================
def main():
    ensure_dir(OUT_DIR)

    print("1) Loading model...")
    model = pysd.read_vensim(MODEL_PATH)
    print("   Model loaded.")

    PY_MODEL_PATH = str(Path(model.py_model_file).resolve())
    assert os.path.exists(PY_MODEL_PATH), PY_MODEL_PATH
    print("   Compiled model:", PY_MODEL_PATH)

    print("2) Name matching...")
    resolve = resolve_names(model)

    # --- resolve continuous LHS bounds ---
    bounds_py = {}
    for k, v in BOUNDS_USER.items():
        py = resolve(k)
        if py is None:
            raise ValueError(f"Lever not found: {k}")
        bounds_py[py] = v

    # --- resolve discrete year params (NOT in LHS) ---
    targets_py = []
    for t in TARGET_OUTPUTS_USER:
        py = resolve(t)
        if py is None:
            raise ValueError(f"Target not found: {t}")
        targets_py.append(py)

    print("   Target mappings:")
    for u, p in zip(TARGET_OUTPUTS_USER, targets_py):
        print(f"     {u:22s} -> {p}")

    print("3) LHS (excluding year parameters)...")
    grid = lhs(bounds_py, N_SAMPLES, seed=0)

    # Add year parameters as discrete values
    rng = np.random.default_rng(0)

    policy_py = resolve("policy_year")
    zpg_py = resolve("zero_population_growth_time")
    fce_py = resolve("fertility_control_effectiveness_time")
    llpit_py = resolve("land_life_policy_implementation_time")

    policy_choices = [1975, 1995, 2015, 2020]

    grid[policy_py] = rng.choice(policy_choices, size=N_SAMPLES, replace=True).astype(int)
    grid[zpg_py] = grid[policy_py]
    grid[fce_py] = grid[policy_py]
    grid[llpit_py] = rng.choice(policy_choices, size=N_SAMPLES, replace=True).astype(int)
    grid.to_csv(os.path.join(OUT_DIR, "params.csv"), index=False)

    times = np.arange(TIME_START, TIME_END + DT, DT)
    pd.Series(times, name="time").to_csv(os.path.join(OUT_DIR, "time.csv"), index=False)


    print("4) Simulations (PARALLEL)...")

    dtw_factor = max(1, int(round(DTW_TARGET_DT / DT)))

    T = len(times)
    T_dtw = len(times[::dtw_factor])

    full_arr = {v: np.empty((N_SAMPLES, T), dtype=np.float32) for v in targets_py}
    dtw_arr = {v: np.empty((N_SAMPLES, T_dtw), dtype=np.float32) for v in targets_py}

    tasks = [(PY_MODEL_PATH, grid.iloc[i].to_dict(), targets_py, times) for i in range(N_SAMPLES)]

    n_workers = max(1, os.cpu_count() - 1)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:

        futures = {ex.submit(_run_one, tasks[i]): i for i in range(N_SAMPLES)}

        done = 0

        for fut in as_completed(futures):

            i = futures[fut]
            out = fut.result()

            for v in targets_py:
                y = out[v]
                full_arr[v][i, :] = y
                dtw_arr[v][i, :] = y[::dtw_factor]

            done += 1

            if done % 25 == 0:
                print(f"done {done}/{N_SAMPLES}")


    # =================================================
    # SAVE WIDE CSV
    # =================================================
    for u, p in zip(TARGET_OUTPUTS_USER, targets_py):
        df_full = pd.DataFrame(full_arr[p], columns=times)
        df_full.index.name = "run"
        df_full.to_csv(os.path.join(OUT_DIR, f"{u}_full_df.csv"))

        df_dtw = pd.DataFrame(dtw_arr[p], columns=times[::dtw_factor])
        df_dtw.index.name = "run"
        df_dtw.to_csv(os.path.join(OUT_DIR, f"{u}_dtw_df.csv"))



    print("\nSTAGE-1 FULL COMPLETED")
    print("   - CSV only")
    print("   - DTW ready")
    print("   - Stage-2 compatible")

# =====================================================
if __name__ == "__main__":
    main()
