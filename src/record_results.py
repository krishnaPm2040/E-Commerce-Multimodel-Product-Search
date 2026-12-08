"""M2.5 - Copy saved scores into the Results tab of the project Excel.

    python -m src.record_results --xlsx "Multimodal_Product_Search.xlsx"

Reads results/baseline_auto.json (made by notebooks/07_baseline_auto.ipynb) and fills the row
"Pretrained CLIP". By default a NEW file (<name>_updated.xlsx) is written, so the original is safe.
Only the cells for the given test set are touched; formulas and everything else stay as they were.
"""
import argparse
import datetime
import json
from pathlib import Path

import openpyxl

from src import config

SHEET = "Results"
# (test set, metric) -> column of the Results tab
COLUMNS = {
    ("human", "Recall@5"): "B", ("human", "Recall@10"): "C",
    ("human", "MRR"): "D", ("human", "nDCG@10"): "E",
    ("image", "Recall@10"): "F",
    ("auto", "Recall@10"): "G",
}
DATE_COL, NOTES_COL = "H", "I"


def find_row(ws, approach):
    """Row of the approach name in column A."""
    for row in range(1, ws.max_row + 1):
        if str(ws[f"A{row}"].value).strip() == approach:
            return row
    names = [ws[f"A{r}"].value for r in range(5, 9)]
    raise ValueError(f"approach '{approach}' not found in column A; rows there: {names}")


def record_scores(xlsx_in, xlsx_out, approach, test_set, scores, note=None, run_date=None):
    """Write one approach's scores for one test set. Returns {cell: value} that were written."""
    metrics = {m: col for (ts, m), col in COLUMNS.items() if ts == test_set}
    if not metrics:
        raise ValueError(f"unknown test set '{test_set}'; use human, image or auto")
    missing = [m for m in metrics if m not in scores]
    if missing:
        raise ValueError(f"scores for '{test_set}' are missing {missing}")

    wb = openpyxl.load_workbook(xlsx_in)
    ws = wb[SHEET]
    row = find_row(ws, approach)

    written = {}
    for metric, col in metrics.items():
        ws[f"{col}{row}"] = round(float(scores[metric]), 4)
        written[f"{col}{row}"] = ws[f"{col}{row}"].value
    ws[f"{DATE_COL}{row}"] = run_date or datetime.date.today()
    if note:
        old = ws[f"{NOTES_COL}{row}"].value
        if not old:
            ws[f"{NOTES_COL}{row}"] = note
        elif note not in str(old):
            ws[f"{NOTES_COL}{row}"] = f"{old}; {note}"
        written[f"{NOTES_COL}{row}"] = ws[f"{NOTES_COL}{row}"].value
    wb.save(xlsx_out)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description="Copy saved baseline scores into the Results tab.")
    p.add_argument("--xlsx", required=True, help="path to the project Excel file")
    p.add_argument("--json", default=str(config.RESULTS_DIR / "baseline_auto.json"))
    p.add_argument("--approach", default="Pretrained CLIP")
    p.add_argument("--test-set", default="auto", choices=["auto", "human", "image"])
    p.add_argument("--rule", default="attribute", choices=["attribute", "attribute_core", "exact_item"],
                   help="which score goes into the tab (use the same one for every approach)")
    p.add_argument("--out", default=None, help="output file (default: <name>_updated.xlsx)")
    p.add_argument("--inplace", action="store_true", help="overwrite the Excel file (close it first)")
    args = p.parse_args(argv)

    saved = json.loads(Path(args.json).read_text())
    scores = saved["scores"][args.rule]
    others = "; ".join(f"{name} R@10={block['Recall@10']:.4f}"
                       for name, block in saved["scores"].items() if name != args.rule)
    note = (f"{args.test_set} set, {args.rule} rule (n={scores['n_queries']}); {others}; "
            f"{saved.get('model', '')} {saved.get('weights', '')}, k={saved.get('k', '')}")

    src = Path(args.xlsx)
    out = src if args.inplace else Path(args.out) if args.out else src.with_name(src.stem + "_updated.xlsx")
    written = record_scores(src, out, args.approach, args.test_set, scores, note)
    print(f"saved -> {out}")
    for cell, value in written.items():
        print(f"  {cell}: {value}")


if __name__ == "__main__":
    main()