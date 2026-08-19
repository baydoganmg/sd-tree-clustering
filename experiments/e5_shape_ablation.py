"""invwf shape-only DTW ablation: per-run normalization removes amplitude; do the
Saleh-relevant adjustment-time parameters surface once scale is gone?
Writes results/e5_shape_ablation/{splits.csv, summary.json}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import sdlib

OUT = sdlib.RESULTS / "e5_shape_ablation"
OUT.mkdir(exist_ok=True)

res = sdlib.run_case("invwf", seed=0)  # cached amplitude-preserving reference
X = res["X"].reset_index(drop=True)

Y = np.load(sdlib.CACHE / "invwf_s0_std_sim.npz")["Y_dtw"].astype(np.float64)
Yn = sdlib.stage2.normalize_outputs(Y, "per_series")  # per-run min-max: shape only
dist_df, _ = sdlib.stage2.dtw_pairwise_multi_stage2(
    Yn, axis_names=sdlib.CASE_CFG["invwf"]["axis_names"], return_axis_dtws=True,
    row_norm="none", labels=np.arange(Y.shape[0]))
dsum = dist_df.values * Y.shape[1]

tree, leaf_ids, names, _, _ = sdlib.fit_tree(X, dsum)
rules, _ = sdlib.leaf_rules(tree, X, 4)

rows = []
def walk(node, depth=0):
    if node is None or getattr(node, "is_terminal", True):
        return
    rows.append(dict(depth=depth, variable=X.columns[int(node.column)],
                     threshold=float(node.threshold)))
    walk(node.left, depth + 1)
    walk(node.right, depth + 1)
walk(tree.Tree)
S = pd.DataFrame(rows)
S.to_csv(OUT / "splits.csv", index=False)

summary = dict(
    n_leaves=int(len(np.unique(leaf_ids))),
    ari_vs_amplitude_partition=float(adjusted_rand_score(res["leaf_ids"], leaf_ids)),
    split_vars=S["variable"].value_counts().to_dict(),
    amplitude_split_vars=dict(pd.Series(
        [X.columns[int(c)] for c in []]).value_counts()) if False else None,
)
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=1)
with open(OUT / "rules.json", "w") as f:
    json.dump({names[int(k)]: v for k, v in rules.items()}, f, indent=1)
print(json.dumps(summary, indent=1), flush=True)
print("SHAPE_ABLATION_DONE", flush=True)
