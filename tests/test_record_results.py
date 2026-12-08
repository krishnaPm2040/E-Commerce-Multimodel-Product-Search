"""Tests for src/record_results.py, on a small copy of the Results tab layout."""
import datetime
import json

import openpyxl
import pytest

from src.record_results import find_row, main, record_scores


@pytest.fixture
def xlsx(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Results"
    ws["A1"] = "Results"
    ws["A5"] = "Approach"
    for r, name in zip((6, 7, 8), ("Pretrained CLIP", "Fine-tuned CLIP", "Fine-tuned CLIP + filters")):
        ws[f"A{r}"] = name
    ws["A9"] = "Gain of best vs baseline (first row)"
    ws["G9"] = '=IF(COUNT(G6:G8)<2,"",MAX(G7:G8)-G6)'
    ws["I6"] = "first run"
    path = tmp_path / "book.xlsx"
    wb.save(path)
    return path


SCORES = {"Recall@5": 0.61238, "Recall@10": 0.72341, "MRR": 0.4, "nDCG@10": 0.3, "n_queries": 4445}


def test_auto_score_goes_into_column_g_of_the_right_row(xlsx, tmp_path):
    out = tmp_path / "out.xlsx"
    written = record_scores(xlsx, out, "Pretrained CLIP", "auto", SCORES, note="attribute rule",
                            run_date=datetime.date(2026, 12, 5))
    ws = openpyxl.load_workbook(out)["Results"]
    assert ws["G6"].value == 0.7234                       # Recall@10 0.72341, rounded to 4 places
    assert ws["H6"].value.date() == datetime.date(2026, 12, 5)
    assert ws["I6"].value == "first run; attribute rule"  # existing note kept, new one added
    assert written["G6"] == 0.7234


def test_nothing_else_is_touched(xlsx, tmp_path):
    out = tmp_path / "out.xlsx"
    record_scores(xlsx, out, "Pretrained CLIP", "auto", SCORES)
    ws = openpyxl.load_workbook(out)["Results"]
    assert ws["G9"].value == '=IF(COUNT(G6:G8)<2,"",MAX(G7:G8)-G6)'      # formula survives
    assert all(ws[f"{c}6"].value is None for c in "BCDEF")                # human/image cells empty
    assert all(ws[f"G{r}"].value is None for r in (7, 8))                 # other approaches empty


def test_original_file_is_not_changed(xlsx, tmp_path):
    record_scores(xlsx, tmp_path / "out.xlsx", "Pretrained CLIP", "auto", SCORES)
    assert openpyxl.load_workbook(xlsx)["Results"]["G6"].value is None


def test_human_set_fills_four_columns(xlsx, tmp_path):
    out = tmp_path / "out.xlsx"
    record_scores(xlsx, out, "Fine-tuned CLIP", "human", SCORES)
    ws = openpyxl.load_workbook(out)["Results"]
    assert [ws[f"{c}7"].value for c in "BCDE"] == [0.6124, 0.7234, 0.4, 0.3]


def test_same_note_is_not_added_twice(xlsx, tmp_path):
    a, b = tmp_path / "a.xlsx", tmp_path / "b.xlsx"
    record_scores(xlsx, a, "Pretrained CLIP", "auto", SCORES, note="same note")
    record_scores(a, b, "Pretrained CLIP", "auto", SCORES, note="same note")
    assert openpyxl.load_workbook(b)["Results"]["I6"].value == "first run; same note"


def test_bad_inputs(xlsx, tmp_path):
    out = tmp_path / "out.xlsx"
    with pytest.raises(ValueError):
        record_scores(xlsx, out, "Some other model", "auto", SCORES)           # no such row
    with pytest.raises(ValueError):
        record_scores(xlsx, out, "Pretrained CLIP", "weird", SCORES)           # no such test set
    with pytest.raises(ValueError):
        record_scores(xlsx, out, "Pretrained CLIP", "auto", {"MRR": 0.1})      # Recall@10 missing
    assert find_row(openpyxl.load_workbook(xlsx)["Results"], "Fine-tuned CLIP") == 7


def test_command_line_reads_the_saved_json(xlsx, tmp_path):
    saved = tmp_path / "baseline_auto.json"
    saved.write_text(json.dumps({
        "scores": {"attribute": SCORES, "exact_item": {**SCORES, "Recall@10": 0.05}},
        "model": "ViT-B-32", "weights": "openai", "k": 10}))
    main(["--xlsx", str(xlsx), "--json", str(saved)])
    ws = openpyxl.load_workbook(tmp_path / "book_updated.xlsx")["Results"]
    assert ws["G6"].value == 0.7234                                            # attribute rule by default
    assert "exact_item R@10=0.0500" in ws["I6"].value                          # the other score is in the note
    assert "ViT-B-32" in ws["I6"].value
