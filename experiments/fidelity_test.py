"""dt-fidelity test: can the W3 multi-seed arm integrate at dt=0.5 or 1.0?

10 paired parameter draws (seed 0 grid head) run at TIME STEP 0.125 / 0.5 / 1.0;
compare the 4 target trajectories at the common dt=1 grid. Writes results/e3_world3/dt_fidelity.csv
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import sdlib  # noqa: E402

OUT = sdlib.RESULTS / "e3_world3"
OUT.mkdir(parents=True, exist_ok=True)
NRUNS = 10

grid = sdlib.w3_grid(0, 1000).head(NRUNS)
resolve = sdlib.name_resolver("world3")
targets = [resolve(t) for t in sdlib.CASE_CFG["world3"]["targets_user"]]
t_store = np.arange(1900.0, 2101.0, 1.0)  # dt=1 storage everywhere

runs = {}
for dt in (1.0, 0.5, 0.125):
    params_extra = {"time_step": dt}
    t0 = time.time()
    g = grid.copy()
    for k, v in params_extra.items():
        g[k] = v
    Yf, _ = sdlib.simulate("world3", g, targets, t_store, dtw_factor=1, workers=None,
                           log_every=5)
    runs[dt] = Yf.astype(np.float64)
    print(f"[fidelity] dt={dt}: {NRUNS} runs in {time.time()-t0:.0f}s", flush=True)

rows = []
ref = runs[0.125]
for dt in (0.5, 1.0):
    Y = runs[dt]
    denom = np.abs(ref).max(axis=2, keepdims=True) + 1e-12
    rel = np.abs(Y - ref) / denom
    for a, name in enumerate(sdlib.CASE_CFG["world3"]["axis_names"]):
        rows.append(dict(dt=dt, axis=name,
                         max_rel_err=float(rel[:, a, :].max()),
                         mean_rel_err=float(rel[:, a, :].mean())))
T = pd.DataFrame(rows)
T.to_csv(OUT / "dt_fidelity.csv", index=False)
print(T.round(5).to_string(index=False), flush=True)
print("FIDELITY_DONE", flush=True)
