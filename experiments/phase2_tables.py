"""Phase 2 — generate LaTeX table fragments from experiment CSVs.

Writes to experiments/latex/: rt_rules.tex (Table 1 + per-leaf validation columns),
baselines_teacup.tex (E2 method table). Numbers come ONLY from the CSVs (no hand-typing),
so Phase-4 reconciliation is by construction.
"""
from pathlib import Path

import numpy as np
import pandas as pd

REV = Path("/media/baydogan/files/Research/SD/TugrulMelis/TreeClustering_Article_Final/experiments")
TEX = REV / "latex"
TEX.mkdir(exist_ok=True)


def fmt_rule(lo, hi, prec=2):
    """Interval text like the paper's Table 1 (>x, <=y, x<.<=y)."""
    lo_f = None if np.isinf(lo) else round(float(lo), prec)
    hi_f = None if np.isinf(hi) else round(float(hi), prec)
    if lo_f is not None and hi_f is not None:
        return f"${lo_f} < \\cdot \\leq {hi_f}$"
    if hi_f is not None:
        return f"$\\leq {hi_f}$"
    if lo_f is not None:
        return f"$> {lo_f}$"
    return "--"


def table_rt_rules():
    """Table 1: rules + n + analytical agreement + crossings + overshoot."""
    A = pd.read_csv(REV / "results/e1/labeled_assignments.csv")
    S = pd.read_csv(REV / "results/e1/cluster_summary.csv")
    S = S.set_index("cluster")
    # per-cluster interval bounds from the member min/max is WRONG (empirical); parse from rules
    import json
    import re
    rules = json.load(open(REV.parent / "experiments/results/teacup_s0/rules.json"))

    def bounds_from(txt, var):
        lo, hi = -np.inf, np.inf
        for m in re.finditer(r"([\d.]+)?\s*[<≤]\s*" + var + r"\s*[<≤]\s*([\d.]+)", txt):
            if m.group(1):
                lo = max(lo, float(m.group(1)))
            hi = min(hi, float(m.group(2)))
        for m in re.finditer(var + r"\s*(≤|<|≥|>)\s*([\d.]+)", txt):
            op, v = m.group(1), float(m.group(2))
            if op in ("≤", "<"):
                hi = min(hi, v)
            else:
                lo = max(lo, v)
        return lo, hi

    rows = []
    for cname in sorted(rules, key=lambda c: int(c[1:])):
        txt = rules[cname]
        tad = bounds_from(txt, "temperature_adjustment_delay")
        pdl = bounds_from(txt, "perception_delay")
        s = S.loc[cname]
        rows.append(
            f"{cname}  & {fmt_rule(*tad)} & {fmt_rule(*pdl)} & {int(s['n'])} & "
            f"{s['osc_share']:.2f} & {s['med_cross']:.0f} & {s['med_overshoot']:.2f} \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[h]\n\\centering\n\\small\n"
        "\\begin{tabular}{lllrrrr}\n\\hline\n"
        "Cluster & Temp.\\ Adjustment Delay & Perception Delay & $n$ & "
        "Osc.\\ share & Med.\\ crossings & Med.\\ rel.\\ overshoot \\\\\n\\hline\n"
        + body +
        "\n\\hline\n\\end{tabular}\n"
        "\\caption{Parameter rules extracted from the tree for each cluster, with per-cluster "
        "validation against the analytical oscillation condition (Adjustment Delay $< 4\\times$ "
        "Perception Delay): share of members satisfying the condition, median number of "
        "equilibrium crossings, and median overshoot amplitude relative to the initial "
        "displacement. The dot ($\\cdot$) stands for the parameter name.}\n"
        "\\label{tab:rt_rules}\n\\end{table}\n")
    (TEX / "rt_rules.tex").write_text(tex)
    print("[tex] rt_rules.tex")


def table_baselines():
    M = pd.read_csv(REV / "results/e2_teacup/method_table.csv")
    label = {
        "ours_single_pass": "Single-pass DTW tree (ours)",
        "kmedoids2_PRIM": "DTW $k$-medoids ($k{=}2$) + PRIM",
        "kmedoids2_CART": "DTW $k$-medoids ($k{=}2$) + CART",
        "hier2_PRIM": "Hierarchical ($k{=}2$) + PRIM",
        "kmedoids15_PRIM": "DTW $k$-medoids ($k{=}15$) + PRIM",
        "kmedoids15_CART": "DTW $k$-medoids ($k{=}15$) + CART",
        "hier15_PRIM": "Hierarchical ($k{=}15$) + PRIM",
    }
    rows = []
    for _, r in M.iterrows():
        rows.append(
            f"{label.get(r['method'], r['method'])} & {int(r['k'])} & "
            f"{r['macro_coverage']:.3f} & {r['macro_density']:.3f} & "
            f"{int(r['n_regions'])} & {int(r['overlapping_pairs'])} & "
            f"{int(r['unexplained_runs'])} & {r['gt_kappa']:.3f} & {r['gs_recall']:.3f} \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[h]\n\\centering\n\\small\n"
        "\\begin{tabular}{lrrrrrrrr}\n\\hline\n"
        "Method & $k$ & Coverage & Density & Regions & Overlaps & Unexpl. & "
        "$\\kappa$ & GS recall \\\\\n\\hline\n"
        + body +
        "\n\\hline\n\\end{tabular}\n"
        "\\caption{Single-pass tree vs.\\ two-stage cluster-then-rule pipelines on the identical "
        "DTW matrix (temperature model, seed 0). Coverage/density are macro-averaged over "
        "clusters, one-vs-rest, following ter Horst et al.\\ (2026); all methods share the same "
        "minimum region mass (30 runs). $\\kappa$ = agreement of the region-majority behavior "
        "prediction with the analytical oscillation condition; GS recall = recall of the "
        "analytically goal-seeking minority class.}\n"
        "\\label{tab:baselines_rt}\n\\end{table}\n")
    (TEX / "baselines_teacup.tex").write_text(tex)
    print("[tex] baselines_teacup.tex")


if __name__ == "__main__":
    table_rt_rules()
    table_baselines()
