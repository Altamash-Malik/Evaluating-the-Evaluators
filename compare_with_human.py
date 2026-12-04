"""
Compares every pipeline's predicted D1-D4 scores against the Human ground-truth
scores in test_data.xlsx.

For each (pipeline, record) pair and each dimension (D1-D4):
    verdict = "T" if |predicted - human| < 2, else "F"
A record's overall verdict is PASS if T's outnumber F's among its four
dimension verdicts, otherwise FAIL (a tie counts as FAIL). Dimensions that
can't be compared (missing/NA on either side) are excluded from that vote;
if none of the four can be compared the record is "N/A".

Run each pipeline script first so its results_*.json file exists, then run
this script. Outputs:
  - comparison_details.csv   (one row per pipeline x record)
  - comparison_details.json  (same data, nested)
  - a console summary table
"""

import csv
import json
import os

import pandas as pd

from config import EXCEL_FILE_PATH, SHEET_NAME, JURY_MODELS

DIMENSIONS = ["D1", "D2", "D3", "D4"]

DIMENSION_KEYS = {
    "D1": "data_fidelity",
    "D2": "narrative_coherence",
    "D3": "audience_appropriateness",
    "D4": "creator_voice_alignment",
}

HUMAN_COLUMN_PREFIXES = {
    "D1": "Human D1",
    "D2": "Human D2",
    "D3": "Human D3",
    "D4": "Human D4",
}

HUMAN_COLUMN_EXACT = {
    "D1": "human_D1",
    "D2": "human_D2",
    "D3": "human_D3",
    "D4": "human_D4",
}


def to_int_score(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return None
    return None


def get_dims(entry):
    if not isinstance(entry, dict):
        return {dim: None for dim in DIMENSIONS}
    return {
        dim: to_int_score((entry.get(DIMENSION_KEYS[dim]) or {}).get("score"))
        for dim in DIMENSIONS
    }


def load_single(path, pipeline_key):
    """Pipelines that evaluate with one model and save a flat list of records.

    Returns a list in file order (not a dict keyed by id): the "ID"/"record_id"
    column is NOT unique in the 120-row dataset (each question has 8 rows, one
    per creator/audience/model combo), so matching must be positional against
    the same EXCEL_FILE_PATH the pipeline script read, in order.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return [(rec.get("record_id"), {pipeline_key: get_dims(rec.get("evaluation"))}) for rec in data]


def load_jury_single_stage(path, pipeline_key):
    """prompt2_jury.py: {"results": [{"id":.., "models": {"model_1": {...4 dims...}, ...}}]}"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    out = []
    for rec in data.get("results", []):
        models = rec.get("models") or {}
        row = {f"{pipeline_key}:{model_key}": get_dims(model_val) for model_key, model_val in models.items()}
        out.append((rec.get("id"), row))
    return out


def load_twostage_single(path, pipeline_key):
    """prompt3_withgemininew.py / prompt3_withgroqnew.py: {"results": [{"id":.., "evaluation_result": {...4 dims...}}]}"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return [(rec.get("id"), {pipeline_key: get_dims(rec.get("evaluation_result"))}) for rec in data.get("results", [])]


def load_twostage_jury(path, pipeline_key):
    """prompt3_jurynew.py: {"results": [{"id":.., "models": {"model_1": {"evaluation_result": {...}}, ...}}]}"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    out = []
    for rec in data.get("results", []):
        models = rec.get("models") or {}
        row = {
            f"{pipeline_key}:{model_key}": get_dims((model_val or {}).get("evaluation_result"))
            for model_key, model_val in models.items()
        }
        out.append((rec.get("id"), row))
    return out


JURY_MODEL_KEYS = list(JURY_MODELS.keys())

PIPELINES = [
    {"key": "prompt1_withgemini", "file": "results_prompt1_withgemini.json",
     "loader": load_single, "labels": ["prompt1_withgemini"]},
    {"key": "propmt2_withgemini", "file": "results_propmt2_withgemini.json",
     "loader": load_single, "labels": ["propmt2_withgemini"]},
    {"key": "prompt2_withgroq", "file": "results_prompt2_withgroq.json",
     "loader": load_single, "labels": ["prompt2_withgroq"]},
    {"key": "prompt2_jury", "file": "results_prompt2_jury.json",
     "loader": load_jury_single_stage,
     "labels": [f"prompt2_jury:{m}" for m in JURY_MODEL_KEYS]},
    {"key": "prompt3_withgemininew", "file": "results_prompt3_withgemininew.json",
     "loader": load_twostage_single, "labels": ["prompt3_withgemininew"]},
    {"key": "prompt3_withgroqnew", "file": "results_prompt3_withgroqnew.json",
     "loader": load_twostage_single, "labels": ["prompt3_withgroqnew"]},
    {"key": "prompt3_jurynew", "file": "results_prompt3_jurynew.json",
     "loader": load_twostage_jury,
     "labels": [f"prompt3_jurynew:{m}" for m in JURY_MODEL_KEYS]},
]


def find_column(df, dim):
    exact = HUMAN_COLUMN_EXACT[dim]
    if exact in df.columns:
        return exact
    prefix = HUMAN_COLUMN_PREFIXES[dim]
    for col in df.columns:
        if col.strip().startswith(prefix):
            return col
    return None


def load_human_scores(excel_path, sheet_name):
    """Returns a list in file row order (see load_single docstring for why not a dict)."""
    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    dim_columns = {dim: find_column(df, dim) for dim in DIMENSIONS}
    missing = [dim for dim, col in dim_columns.items() if col is None]
    if missing:
        raise RuntimeError(f"Could not find Excel columns for: {missing}")

    human = []
    for _, row in df.iterrows():
        rid = row.get("ID")
        human.append((
            None if pd.isna(rid) else str(rid),
            {dim: to_int_score(row.get(dim_columns[dim])) for dim in DIMENSIONS},
        ))
    return human


def verdict(predicted, human):
    if predicted is None or human is None:
        return None
    return "T" if abs(predicted - human) < 2 else "F"


def majority(verdicts):
    counted = [v for v in verdicts if v is not None]
    if not counted:
        return "N/A"
    return "PASS" if counted.count("T") > counted.count("F") else "FAIL"


def main():
    human_scores = load_human_scores(EXCEL_FILE_PATH, SHEET_NAME)
    print(f"Loaded {len(human_scores)} human-scored records from {EXCEL_FILE_PATH}\n")

    rows = []
    summary = {}

    for pipeline in PIPELINES:
        path = pipeline["file"]
        if not os.path.exists(path):
            print(f"[SKIP] {pipeline['key']}: {path} not found - run {pipeline['key']}.py first.")
            continue

        model_scores = pipeline["loader"](path, pipeline["key"])

        if len(model_scores) != len(human_scores):
            print(f"[WARN] {pipeline['key']}: {len(model_scores)} result rows vs {len(human_scores)} "
                  f"human rows - positional alignment requires both to come from the same "
                  f"EXCEL_FILE_PATH, in the same row order.")

        for row_num in range(min(len(human_scores), len(model_scores))):
            human_rid, human_dims = human_scores[row_num]
            judge_rid, record_entry = model_scores[row_num]
            record_id = human_rid if human_rid is not None else judge_rid

            for label in pipeline["labels"]:
                dims = record_entry.get(label, {dim: None for dim in DIMENSIONS})
                dim_verdicts = {dim: verdict(dims[dim], human_dims[dim]) for dim in DIMENSIONS}
                overall = majority(dim_verdicts.values())

                row = {"pipeline": label, "row_num": row_num, "record_id": record_id}
                for dim in DIMENSIONS:
                    row[f"{dim}_pred"] = dims[dim]
                    row[f"{dim}_human"] = human_dims[dim]
                    row[f"{dim}_verdict"] = dim_verdicts[dim]
                row["overall"] = overall
                rows.append(row)

                bucket = summary.setdefault(label, {"PASS": 0, "FAIL": 0, "N/A": 0})
                bucket[overall] += 1

    if not rows:
        print("\nNo pipeline result files found. Run the pipeline scripts first.")
        return

    csv_path = "comparison_details.csv"
    fieldnames = ["pipeline", "row_num", "record_id"] + [
        f"{dim}_{suffix}" for dim in DIMENSIONS for suffix in ("pred", "human", "verdict")
    ] + ["overall"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = "comparison_details.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print(f"{'='*100}")
    print("SUMMARY (majority vote across D1-D4, diff >= 2 counts as False)")
    print(f"{'='*100}\n")

    for label, counts in summary.items():
        graded = counts["PASS"] + counts["FAIL"]
        accuracy = f"{counts['PASS']}/{graded} ({100 * counts['PASS'] / graded:.0f}%)" if graded else "N/A"
        print(f"  {label:35s} PASS={counts['PASS']:<3} FAIL={counts['FAIL']:<3} N/A={counts['N/A']:<3}  Accuracy={accuracy}")

    print(f"\n{'='*100}")
    print(f"Details saved to: {csv_path} and {json_path}")
    print(f"{'='*100}\n")


if __name__ == "__main__":
    main()
