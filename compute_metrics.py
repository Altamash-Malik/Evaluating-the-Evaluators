"""
Computes Mean Absolute Error, Ordinal Krippendorff's Alpha (judge vs. human),
Pairwise Ordering Accuracy, Leniency Index, and Degenerate Baselines
(const4, const5, const_optimal) for every pipeline/model against the human
D1-D4 reference in EXCEL_FILE_PATH.

Fault-Detection AUC, Diagnostic Specificity, and Agreement Ratio are not
implemented here: they require a fault-injection dataset (deliberately
corrupted items with a known target dimension) and a double-annotated human
subset, neither of which exist in this project yet.

Run the pipeline scripts first so their results_*.json files exist, then run
this script. Outputs metrics_summary.csv and a console table.
"""

import csv
import os
from itertools import combinations

import krippendorff
import numpy as np

from config import EXCEL_FILE_PATH, SHEET_NAME
from compare_with_human import DIMENSIONS, PIPELINES, load_human_scores


def mae(human, judge):
    pairs = [(h, s) for h, s in zip(human, judge) if h is not None and s is not None]
    if not pairs:
        return None
    return sum(abs(h - s) for h, s in pairs) / len(pairs)


def leniency(human, judge):
    pairs = [(h, s) for h, s in zip(human, judge) if h is not None and s is not None]
    if not pairs:
        return None
    return sum(1 for h, s in pairs if s > h) / len(pairs)


def poa(human, judge):
    idx = [i for i in range(len(human)) if human[i] is not None and judge[i] is not None]
    total = 0
    total_score = 0.0
    for i, j in combinations(idx, 2):
        hi, hj = human[i], human[j]
        if hi == hj:
            continue
        total += 1
        si, sj = judge[i], judge[j]
        if si == sj:
            total_score += 0.5
        else:
            human_sign = hi > hj
            judge_sign = si > sj
            total_score += 1.0 if human_sign == judge_sign else 0.0
    return (total_score / total) if total else None


def ordinal_alpha(human, judge):
    idx = [i for i in range(len(human)) if human[i] is not None and judge[i] is not None]
    if len(idx) < 2:
        return None
    data = np.array([
        [float(human[i]) for i in idx],
        [float(judge[i]) for i in idx],
    ])
    try:
        return krippendorff.alpha(reliability_data=data, level_of_measurement="ordinal")
    except (ZeroDivisionError, ValueError):
        return None


def const_optimal_k(human_values):
    valid = [h for h in human_values if h is not None]
    if not valid:
        return None
    best_k, best_mae = None, None
    for k in range(1, 6):
        m = sum(abs(h - k) for h in valid) / len(valid)
        if best_mae is None or m < best_mae:
            best_mae, best_k = m, k
    return best_k


def evaluate(human_by_dim, judge_by_dim, label):
    row = {"system": label}
    for dim in DIMENSIONS:
        h, j = human_by_dim[dim], judge_by_dim[dim]
        row[f"{dim}_MAE"] = mae(h, j)
        row[f"{dim}_Alpha"] = ordinal_alpha(h, j)
        row[f"{dim}_POA"] = poa(h, j)
        row[f"{dim}_Leniency"] = leniency(h, j)
    return row


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "N/A"


def main():
    human_scores = load_human_scores(EXCEL_FILE_PATH, SHEET_NAME)
    n = len(human_scores)
    print(f"Loaded {n} human-scored rows from {EXCEL_FILE_PATH}\n")

    human_by_dim = {dim: [human_scores[i][1][dim] for i in range(n)] for dim in DIMENSIONS}

    systems = {}

    # Degenerate baselines, computed from the human reference alone (no judge needed).
    for dim in DIMENSIONS:
        systems.setdefault("const5", {})[dim] = [5] * n
        systems.setdefault("const4", {})[dim] = [4] * n
        k = const_optimal_k(human_by_dim[dim])
        systems.setdefault("const_optimal", {})[dim] = [k] * n

    for pipeline in PIPELINES:
        path = pipeline["file"]
        if not os.path.exists(path):
            print(f"[SKIP] {pipeline['key']}: {path} not found - run {pipeline['key']}.py first.")
            continue

        model_scores = pipeline["loader"](path, pipeline["key"])
        if len(model_scores) != n:
            print(f"[WARN] {pipeline['key']}: {len(model_scores)} result rows vs {n} human rows "
                  f"(positional alignment requires both to come from the same EXCEL_FILE_PATH, in order).")
        m = min(len(model_scores), n)

        for label in pipeline["labels"]:
            for dim in DIMENSIONS:
                systems.setdefault(label, {})[dim] = [
                    (model_scores[i][1].get(label) or {}).get(dim) if i < m else None
                    for i in range(n)
                ]

    rows = [evaluate(human_by_dim, judge_by_dim, label) for label, judge_by_dim in systems.items()]

    fieldnames = ["system"] + [f"{dim}_{metric}" for dim in DIMENSIONS for metric in ("MAE", "Alpha", "POA", "Leniency")]
    with open("metrics_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'=' * 120}")
    print("METRICS SUMMARY  (MAE: lower=better | Alpha & POA: higher=better, chance floor Alpha~0 / POA=0.5 | Leniency: diagnostic only)")
    print(f"{'=' * 120}\n")
    for row in rows:
        print(f"  {row['system']:30s}", end="")
        for dim in DIMENSIONS:
            print(f" {dim}[MAE={fmt(row[f'{dim}_MAE'])} a={fmt(row[f'{dim}_Alpha'])} "
                  f"POA={fmt(row[f'{dim}_POA'])} Len={fmt(row[f'{dim}_Leniency'])}]", end="")
        print()

    print(f"\nDetails saved to: metrics_summary.csv\n")


if __name__ == "__main__":
    main()
