"""E4 — World3 diagnostics for the tied policy-timing parameters.

Steps (run with: python e4_world3.py <step>):
  merged     refit on cached seed-0 DTW with the 3 tied year-columns merged into one
             `policy_start_year` feature (the honest feature set). Compare vs paper run.
  decoupled  re-simulate seed 0 with the 4 year params sampled independently; does the
             tree separate them once they carry independent signal?
  permimp    permutation importance of each feature on the (merged) partition:
             shuffle column -> re-apply fitted tree -> ARI drop + assignment-change share.
  strat      stratified 4x4 design (policy_start_year x land_life_policy_impl_time balanced,
             n/16 per cell) -> re-run -> compare rules; report realized runs/cell for the
             original i.i.d. design too.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import sdlib

OUT = sdlib.RESULTS / "e4_world3"
OUT.mkdir(parents=True, exist_ok=True)


def splits_by_var(res):
    rows = []

    def walk(node, depth=0):
        if node is None or getattr(node, "is_terminal", True):
            return
        rows.append((depth, res["X"].columns[int(node.column)], float(node.threshold)))
        walk(node.left, depth + 1)
        walk(node.right, depth + 1)

    walk(res["tree"].Tree)
    return pd.DataFrame(rows, columns=["depth", "variable", "threshold"])


def step_merged():
    paper = sdlib.run_case("world3", seed=0, policy_mode="tied", features_mode="paper")
    merged = sdlib.run_case("world3", seed=0, policy_mode="tied", features_mode="merged")
    ari = adjusted_rand_score(paper["leaf_ids"], merged["leaf_ids"])
    sp, sm = splits_by_var(paper), splits_by_var(merged)
    sp.to_csv(OUT / "splits_paper.csv", index=False)
    sm.to_csv(OUT / "splits_merged.csv", index=False)
    out = dict(ari_paper_vs_merged=float(ari),
               n_leaves_paper=paper["meta"]["n_leaves"],
               n_leaves_merged=merged["meta"]["n_leaves"],
               paper_split_vars=sp["variable"].value_counts().to_dict(),
               merged_split_vars=sm["variable"].value_counts().to_dict())
    json.dump(out, open(OUT / "merged.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def step_decoupled():
    dec = sdlib.run_case("world3", seed=0, policy_mode="decoupled", features_mode="paper")
    sd_ = splits_by_var(dec)
    sd_.to_csv(OUT / "splits_decoupled.csv", index=False)
    out = dict(n_leaves=dec["meta"]["n_leaves"],
               split_vars=sd_["variable"].value_counts().to_dict())
    json.dump(out, open(OUT / "decoupled.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def step_permimp():
    res = sdlib.run_case("world3", seed=0, policy_mode="tied", features_mode="merged")
    X, tree, depth = res["X"].reset_index(drop=True), res["tree"], res["meta"]["max_depth"]
    base = np.asarray(tree.apply(X, depth))
    rng = np.random.default_rng(7)
    rows = []
    for col in X.columns:
        aris, changes = [], []
        for _ in range(5):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            lab = np.asarray(tree.apply(Xp, depth))
            aris.append(adjusted_rand_score(base, lab))
            changes.append(float((lab != base).mean()))
        rows.append(dict(variable=col, ari_after_permute=float(np.mean(aris)),
                         ari_drop=float(1 - np.mean(aris)),
                         assignment_change_share=float(np.mean(changes))))
    T = pd.DataFrame(rows).sort_values("ari_drop", ascending=False)
    T.to_csv(OUT / "permutation_importance.csv", index=False)
    print(T.round(3).to_string(index=False), flush=True)


def step_strat():
    # realized cell counts under the original i.i.d. sampling
    paper = sdlib.run_case("world3", seed=0, policy_mode="tied", features_mode="paper")
    g = paper["grid"]
    resolve = sdlib.name_resolver("world3")
    pol, llp = resolve("policy_year"), resolve("land_life_policy_implementation_time")
    iid_cells = g.groupby([pol, llp]).size().rename("n").reset_index()
    iid_cells.to_csv(OUT / "iid_cells.csv", index=False)
    print("[strat] i.i.d. cells: min", iid_cells.n.min(), "max", iid_cells.n.max(), flush=True)

    # balanced 4x4 stratified design (n/16 per cell), continuous via the same LHS
    n = 1000
    grid = sdlib.w3_grid(0, n, policy_mode="tied")  # start from paper grid (continuous part)
    choices = sdlib.W3_YEAR_CHOICES
    cells = [(a, b) for a in choices for b in choices]
    reps = n // len(cells)
    assign = (cells * (reps + 1))[:n]
    rng = np.random.default_rng(99)
    order = rng.permutation(n)
    pol_v = np.empty(n, dtype=int)
    llp_v = np.empty(n, dtype=int)
    for i, idx in enumerate(order):
        pol_v[idx], llp_v[idx] = assign[i]
    zpg = resolve("zero_population_growth_time")
    fce = resolve("fertility_control_effectiveness_time")
    grid[pol] = pol_v
    grid[zpg] = pol_v
    grid[fce] = pol_v
    grid[llp] = llp_v
    strat_cells = grid.groupby([pol, llp]).size()
    print("[strat] stratified cells min/max:", strat_cells.min(), strat_cells.max(), flush=True)

    # simulate + tree via the harness cache machinery (manual, tagged)
    import time
    tag = "world3_s0_strat"
    outd = sdlib.RESULTS / tag
    outd.mkdir(exist_ok=True)
    simf = sdlib.CACHE / f"{tag}_sim.npz"
    cfg = sdlib.CASE_CFG["world3"]
    targets = [resolve(t) for t in cfg["targets_user"]]
    if simf.exists():
        Y_dtw = np.load(simf)["Y_dtw"]
    else:
        t0 = time.time()
        _, Y_dtw = sdlib.simulate("world3", grid, targets, cfg["times"])
        print(f"[strat] simulated in {time.time()-t0:.0f}s", flush=True)
        np.savez_compressed(simf, Y_dtw=Y_dtw)
    grid.to_csv(outd / "params.csv", index=False)
    X = grid.drop(columns=[zpg, fce]).rename(columns={pol: "policy_start_year"})
    dsum, _ = sdlib.compute_dtw(Y_dtw, cfg["axis_names"], tag)
    tree, leaf_ids, names, _, _ = sdlib.fit_tree(X, dsum)
    rules, _ = sdlib.leaf_rules(tree, X, 4)
    with open(outd / "rules.json", "w") as f:
        json.dump({names[k]: v for k, v in rules.items()}, f, indent=1)
    sv = pd.DataFrame(
        [(d, X.columns[int(c)], t) for d, c, t in _walk(tree.Tree)],
        columns=["depth", "variable", "threshold"])
    sv.to_csv(OUT / "splits_strat.csv", index=False)
    print("[strat] split vars:", sv["variable"].value_counts().to_dict(), flush=True)


def _walk(node, depth=0):
    if node is None or getattr(node, "is_terminal", True):
        return []
    return ([(depth, int(node.column), float(node.threshold))]
            + _walk(node.left, depth + 1) + _walk(node.right, depth + 1))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "merged"
    dict(merged=step_merged, decoupled=step_decoupled,
         permimp=step_permimp, strat=step_strat)[step]()
