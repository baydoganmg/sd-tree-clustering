"""Driver (local): E5 inventory-workforce case — seeds 0..9, tied to nothing, fast model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faulthandler
faulthandler.dump_traceback_later(12 * 3600, exit=True)

import time  # noqa: E402

import pandas as pd  # noqa: E402

import sdlib  # noqa: E402

PROG = sdlib.RESULTS / "progress_invwf.csv"

for seed in range(10):
    t0 = time.time()
    res = sdlib.run_case("invwf", seed=seed)
    row = pd.DataFrame([dict(unit=f"seed{seed}", n_leaves=res["meta"]["n_leaves"],
                             minutes=round((time.time() - t0) / 60, 1))])
    row.to_csv(PROG, mode="a", header=not PROG.exists(), index=False)
    print(f"[progress] invwf seed {seed}: {res['meta']['n_leaves']} leaves "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
print("INVWF_ALL_DONE", flush=True)
