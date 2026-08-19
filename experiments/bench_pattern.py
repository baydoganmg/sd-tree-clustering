"""Pattern-label validation: do our tree's leaves align with an INDEPENDENT
5-class behaviour-pattern labelling of the teacup parameter space?

Data: /media/baydogan/files/Research/SD/TugrulMelis/art.csv (cols tad, pd; 1000 runs)
   +  class.csv (one behaviour-pattern label per run: gr2db / nexgr / oscdc / d1gra / d2grb),
row-aligned. The seed-1 (anchor) and seed-0 (reference) teacup trees are applied to the
art params; each leaf predicts its majority pattern class; multi-class macro-F1 +
confusion matrix vs the class.csv labels.

Writes results/bench/pattern_label_validation.csv (per-seed summary + per-class F1)
   and pattern_label_validation.json (confusion matrices, leaf->class map).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlib  # noqa: E402

OUT = sdlib.RESULTS / "bench"
OUT.mkdir(parents=True, exist_ok=True)
SD_DIR = Path("/media/baydogan/files/Research/SD/TugrulMelis")
SEEDS = [1, 0]  # 1 = paper anchor, 0 = reference


def main():
    t0 = time.time()
    art = pd.read_csv(SD_DIR / "art.csv", index_col=0)
    labels = pd.read_csv(SD_DIR / "class.csv", index_col=0)["x"].astype(str).values
    Xa = pd.DataFrame({
        "temperature_adjustment_delay": art["tad"].astype(float).values,
        "perception_delay": art["pd"].astype(float).values,
    })  # column order matches the training params.csv
    assert len(Xa) == len(labels), (len(Xa), len(labels))
    classes = sorted(np.unique(labels))
    print(f"[bench4] art n={len(Xa)}, classes={dict(zip(*np.unique(labels, return_counts=True)))}",
          flush=True)

    rows, blob = [], {"classes": classes}
    for seed in SEEDS:
        res = sdlib.run_case("teacup", seed=seed)  # cached sims/DTW; tree refit
        depth = res["meta"]["max_depth"]
        leaves = np.asarray(res["tree"].apply(Xa, depth)).astype(int)
        leaf_ids = np.unique(leaves)
        maj = {}
        for l in leaf_ids:
            vals, cnts = np.unique(labels[leaves == l], return_counts=True)
            maj[int(l)] = str(vals[np.argmax(cnts)])
        pred = np.array([maj[int(l)] for l in leaves])
        f1m = float(f1_score(labels, pred, average="macro"))
        # macro-F1 over classes with support >= min_leaf(30): the two 3-run classes can
        # never form a leaf majority, so the 5-class macro is structurally capped at ~0.6
        support = pd.Series(labels).value_counts()
        big = sorted(support[support >= 30].index)
        f1m30 = float(f1_score(labels, pred, average="macro", labels=big))
        f1w = float(f1_score(labels, pred, average="weighted"))
        kap = float(cohen_kappa_score(labels, pred))
        acc = float((pred == labels).mean())
        cm = confusion_matrix(labels, pred, labels=classes)
        f1c = f1_score(labels, pred, average=None, labels=classes)
        purity = float(np.mean([np.max(np.unique(labels[leaves == l], return_counts=True)[1])
                                / (leaves == l).sum() for l in leaf_ids]))
        row = dict(seed=seed, n_leaves=len(leaf_ids), n_pred_classes=len(np.unique(pred)),
                   macro_f1=f1m, macro_f1_support30=f1m30, weighted_f1=f1w, kappa=kap,
                   accuracy=acc, mean_leaf_purity=purity)
        for cname, v in zip(classes, f1c):
            row[f"f1_{cname}"] = float(v)
        rows.append(row)
        blob[f"seed{seed}"] = dict(
            leaf_majority_class={str(k): v for k, v in maj.items()},
            confusion_matrix=cm.tolist(),
            confusion_rows="true class (order = classes)",
            per_class_f1={c: float(v) for c, v in zip(classes, f1c)})
        print(f"[bench4] seed {seed}: leaves={len(leaf_ids)} macro-F1={f1m:.3f} "
              f"(support>=30 classes: {f1m30:.3f}) weighted-F1={f1w:.3f} kappa={kap:.3f} "
              f"acc={acc:.3f} pred classes={sorted(np.unique(pred))}", flush=True)
        print(pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
                           columns=[f"pred_{c}" for c in classes]).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pattern_label_validation.csv", index=False)
    with open(OUT / "pattern_label_validation.json", "w") as f:
        json.dump(blob, f, indent=1)
    print(f"[bench4] DONE in {time.time()-t0:.0f}s -> pattern_label_validation.csv/.json",
          flush=True)


if __name__ == "__main__":
    main()
