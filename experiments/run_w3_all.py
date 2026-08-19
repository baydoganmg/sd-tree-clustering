"""Driver (tp): full World3 program at native dt=0.125, sequential.

Order: seed 0 (resumes from synced checkpoint) .. seed 9 [tied/paper], then seed 0
decoupled, then the stratified design. One progress row per completed unit ->
results/progress_w3.csv (interim results reachable mid-run).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faulthandler
faulthandler.dump_traceback_later(40 * 3600, exit=True)

import time  # noqa: E402

import pandas as pd  # noqa: E402

import sdlib  # noqa: E402

PROG = sdlib.RESULTS / "progress_w3.csv"


def log_row(**kw):
    row = pd.DataFrame([kw])
    header = not PROG.exists()
    row.to_csv(PROG, mode="a", header=header, index=False)
    print("[progress]", kw, flush=True)


def main():
    units = sys.argv[1:] or [f"seed{s}" for s in range(10)] + ["decoupled", "strat"]
    for u in units:
        t0 = time.time()
        if u.startswith("seed"):
            res = sdlib.run_case("world3", seed=int(u[4:]), policy_mode="tied",
                                 features_mode="paper")
            log_row(unit=f"{u}_tied_paper", n_leaves=res["meta"]["n_leaves"],
                    minutes=round((time.time() - t0) / 60, 1))
        elif u == "decoupled":
            res = sdlib.run_case("world3", seed=0, policy_mode="decoupled",
                                 features_mode="paper")
            log_row(unit="seed0_decoupled", n_leaves=res["meta"]["n_leaves"],
                    minutes=round((time.time() - t0) / 60, 1))
        elif u == "strat":
            import e4_world3
            e4_world3.step_strat()
            log_row(unit="seed0_strat", n_leaves=-1,
                    minutes=round((time.time() - t0) / 60, 1))
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
