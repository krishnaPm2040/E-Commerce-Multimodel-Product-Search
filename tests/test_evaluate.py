"""Tests for src/evaluate.py (fake text encoder, tiny catalogue)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.embed import l2_normalize
from src.evaluate import (RULE_COLS, build_auto_testset, evaluate_auto, rule_from_labels,
                          save_results, search_in_batches)
from src.index import ProductIndex
from src.metadata import load_metadata


def test_rule_uses_the_labels_in_the_caption():
    row = {"baseColour": "Black", "gender": "Men", "usage": "Casual", "articleType": "Watches", "season": "Winter"}
    assert rule_from_labels(row) == row


def test_missing_labels_are_not_required():
    row = {"baseColour": "Unknown", "gender": "Men", "usage": None, "articleType": "Watches", "season": float("nan")}
    rule = rule_from_labels(row)
    assert rule["baseColour"] is None and rule["usage"] is None and rule["season"] is None
    assert rule["gender"] == "Men" and rule["articleType"] == "Watches"


def test_usage_is_dropped_when_article_type_already_says_it():
    row = {"baseColour": "White", "gender": "Men", "usage": "Sports", "articleType": "Sports Shoes", "season": "Summer"}
    assert rule_from_labels(row)["usage"] is None            # same as the caption logic


@pytest.fixture
def world(tmp_path):
    """30 products: 3 article types x 10; each caption 'q<id>' is encoded as its own product."""
    ids = np.arange(100, 130)
    types = np.repeat(["Dresses", "Tshirts", "Watches"], 10)
    meta_csv = pd.DataFrame({
        "id": ids, "gender": "Women", "masterCategory": "Apparel", "subCategory": "x",
        "articleType": types, "baseColour": "Red", "season": "Summer", "year": 2012,
        "usage": "Casual", "productDisplayName": "n"})
    meta_csv.to_csv(tmp_path / "clean.csv", index=False)
    pd.DataFrame({"id": ids, "caption": [f"q{i}" for i in ids]}).to_csv(tmp_path / "caps.csv", index=False)
    (tmp_path / "split.json").write_text(json.dumps(
        {"train": list(map(int, ids[:20])), "val": [], "test": list(map(int, ids[20:]))}))
    rng = np.random.default_rng(0)
    centre = np.eye(3)[np.repeat([0, 1, 2], 10)]
    emb = l2_normalize(centre * 5 + rng.normal(size=(30, 3)) * 0.5)   # 3 clusters, one per type
    return tmp_path, ids, emb


def test_auto_testset_has_only_test_products(world):
    d, ids, _ = world
    ts = build_auto_testset("test", d / "split.json", d / "caps.csv", d / "clean.csv")
    assert list(ts["id"]) == list(ids[20:]) and list(ts["caption"]) == [f"q{i}" for i in ids[20:]]
    assert set(RULE_COLS) <= set(ts.columns)


def test_perfect_encoder_scores_one(world):
    d, ids, emb = world
    lookup = {f"q{i}": emb[j] for j, i in enumerate(ids)}        # caption -> its own product's vector
    pi = ProductIndex(emb, ids, encode_text=lambda texts: np.stack([lookup[t] for t in texts]))
    ts = build_auto_testset("test", d / "split.json", d / "caps.csv", d / "clean.csv")
    scores, found, _ = evaluate_auto(pi, load_metadata(ids, d / "clean.csv"), ts, k=10)
    assert scores["exact_item"]["Recall@10"] == 1.0 and scores["exact_item"]["MRR"] == 1.0
    assert scores["attribute"]["Recall@5"] == 1.0 and scores["attribute"]["nDCG@10"] == pytest.approx(1.0)
    assert scores["attribute"]["n_queries"] == 10 and found.shape == (10, 10)


def test_wrong_encoder_scores_low_on_attributes(world):
    d, ids, emb = world
    wrong = {f"q{i}": emb[(j + 10) % 30] for j, i in enumerate(ids)}   # points at a different article type
    pi = ProductIndex(emb, ids, encode_text=lambda texts: np.stack([wrong[t] for t in texts]))
    ts = build_auto_testset("test", d / "split.json", d / "caps.csv", d / "clean.csv")
    scores, _, _ = evaluate_auto(pi, load_metadata(ids, d / "clean.csv"), ts, k=10)
    assert scores["attribute"]["Recall@5"] == 0.0 and scores["exact_item"]["Recall@10"] == 0.0


def test_batching_does_not_change_results(world):
    d, ids, emb = world
    lookup = {f"q{i}": emb[j] for j, i in enumerate(ids)}
    pi = ProductIndex(emb, ids, encode_text=lambda texts: np.stack([lookup[t] for t in texts]))
    texts = [f"q{i}" for i in ids]
    assert np.array_equal(search_in_batches(pi, texts, 5, batch_size=4),
                          search_in_batches(pi, texts, 5, batch_size=1000))


def test_save_results_keeps_the_settings(tmp_path):
    save_results(tmp_path / "r" / "out.json", {"attribute": {"MRR": 0.5}}, model="ViT-B-32", k=10)
    saved = json.loads((tmp_path / "r" / "out.json").read_text())
    assert saved["scores"]["attribute"]["MRR"] == 0.5 and saved["model"] == "ViT-B-32"
