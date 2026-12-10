"""Tests for src/ft_eval.py (M4.4). No torch and no CLIP needed."""
import json

import pytest

from src import ft_eval
from src.ft_eval import (
    all_test_sets_scored,
    check_ready,
    comparison_table,
    embed_catalogue,
    excel_commands,
    load_selection,
    save_test_results,
    score_test_sets,
)

BLOCK = {"Recall@5": 0.5, "Recall@10": 0.7, "MRR": 0.3, "nDCG@10": 0.2, "n_queries": 10}


def write_json(path, scores, **extra):
    path.write_text(json.dumps({"scores": scores, **extra}), encoding="utf-8")


def make_results(tmp_path, boost=0.1, baseline_rules=("attribute", "attribute_core", "exact_item")):
    """baseline_*.json and ft_*.json; fine-tuned is `boost` better on Recall@10."""
    better = {**BLOCK, "Recall@10": BLOCK["Recall@10"] + boost}
    write_json(tmp_path / "baseline_auto.json", {r: BLOCK for r in baseline_rules})
    write_json(tmp_path / "baseline_human.json", {"attribute": BLOCK})
    write_json(tmp_path / "baseline_image.json", {"attribute": BLOCK})
    write_json(tmp_path / "ft_auto.json", {r: better for r in ("attribute", "attribute_core", "exact_item")})
    write_json(tmp_path / "ft_human.json", {"attribute": better})
    write_json(tmp_path / "ft_image.json", {"attribute": better})


def test_test_sets_cannot_be_used_before_a_model_was_chosen_on_validation(tmp_path):
    with pytest.raises(FileNotFoundError, match="VALIDATION"):
        load_selection(tmp_path)
    with pytest.raises(FileNotFoundError, match="VALIDATION"):
        embed_catalogue(model_dir=tmp_path)                    # fails before CLIP is even loaded
    (tmp_path / "model_info.json").write_text(json.dumps({"run": "lr1e-5"}), encoding="utf-8")
    assert load_selection(tmp_path) == {"run": "lr1e-5"}


def test_check_ready_lists_everything_that_is_missing(tmp_path):
    missing = check_ready(model_dir=tmp_path / "none", results_dir=tmp_path / "none")
    assert any("best.pt" in m for m in missing) and any("model_info.json" in m for m in missing)
    assert sum("baseline_" in m for m in missing) == 3


def test_comparison_shows_the_change_for_every_set_and_metric(tmp_path):
    make_results(tmp_path)
    table = comparison_table(tmp_path)
    assert len(table) == 3 * 4 and set(table["test set"]) == {"auto", "human", "image"}
    row = table[(table["test set"] == "human") & (table["metric"] == "Recall@10")].iloc[0]
    assert row["pretrained"] == 0.7 and row["fine-tuned"] == pytest.approx(0.8) and row["change"] == pytest.approx(0.1)
    assert (table[table["metric"] == "MRR"]["change"] == 0).all()


def test_comparison_uses_the_headline_rule_for_the_auto_set(tmp_path):
    make_results(tmp_path)
    write_json(tmp_path / "ft_auto.json", {"attribute": BLOCK, "attribute_core": {**BLOCK, "Recall@10": 0.95}})
    auto = comparison_table(tmp_path, headline="attribute_core")
    assert auto[(auto["test set"] == "auto") & (auto["metric"] == "Recall@10")].iloc[0]["fine-tuned"] == 0.95


def test_comparison_explains_missing_files_and_missing_rules(tmp_path):
    with pytest.raises(FileNotFoundError, match="baseline_auto.json"):
        comparison_table(tmp_path)
    make_results(tmp_path, baseline_rules=("attribute",))                     # baseline scored with the old evaluate.py
    with pytest.raises(ValueError, match="attribute_core"):
        comparison_table(tmp_path, headline="attribute_core")


def test_done_when_needs_all_three_test_sets_scored(tmp_path):
    assert all_test_sets_scored(tmp_path) is False
    make_results(tmp_path)
    assert all_test_sets_scored(tmp_path) is True
    (tmp_path / "ft_image.json").unlink()
    assert all_test_sets_scored(tmp_path) is False


def test_results_are_saved_in_the_shape_record_results_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(ft_eval, "evaluate_auto", lambda pi, meta, ts, k: ({"attribute": BLOCK, "attribute_core": BLOCK,
                                                                           "exact_item": BLOCK}, None, None))
    monkeypatch.setattr(ft_eval, "evaluate_human", lambda pi, meta, df, k: ({"attribute": BLOCK}, None, ("h", "n")))
    monkeypatch.setattr(ft_eval, "evaluate_image", lambda pi, meta, df, k: ({"attribute": BLOCK}, None, None))
    monkeypatch.setattr(ft_eval, "evaluate_by_group", lambda groups, hits, n: {"easy": BLOCK})
    import pandas as pd
    frame = pd.DataFrame({"difficulty": ["easy"]})
    results = score_test_sets(None, None, auto=frame, human=frame, image=frame)
    assert set(results) == {"auto", "human", "image"} and "by_difficulty" in results["human"]

    info = {"run": "lr1e-5", "selected_on": "validation split (val_recall_at_10, hit rule 'attribute')"}
    paths = save_test_results(results, info, results_dir=tmp_path)
    assert [p.name for p in paths] == ["ft_auto.json", "ft_human.json", "ft_image.json"]
    saved = json.loads((tmp_path / "ft_human.json").read_text(encoding="utf-8"))
    assert saved["scores"]["attribute"]["Recall@10"] == 0.7 and saved["run"] == "lr1e-5"      # what record_results reads
    assert saved["by_difficulty"] == {"easy": BLOCK} and "fine-tuned" in saved["weights"]
    assert all_test_sets_scored(tmp_path) is True


def test_excel_commands_fill_row_seven_in_one_new_file():
    auto, human, image = excel_commands(r"C:\work\Multimodal_Product_Search.xlsx")
    assert '--approach "Fine-tuned CLIP"' in auto and "--test-set auto" in auto and "--inplace" not in auto
    assert "_updated.xlsx" in human and human.endswith("--inplace") and "--test-set human" in human
    assert "--test-set image" in image and "ft_image.json" in image
