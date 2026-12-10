"""Tests for src/val_recall.py: the numpy part (search + scoring) needs no torch and no CLIP."""
import numpy as np
import pandas as pd
import pytest

from src.val_recall import METRICS, RULES, ValRetriever, slug, top_k


def make_world(n_per_group=12):
    """144 products in 12 groups of 12: group = (article type, colour, gender); one-hot vector per group."""
    groups = np.arange(12 * n_per_group) % 12
    types, colours, genders = groups % 3, (groups // 3) % 2, (groups // 6) % 2
    ids = 1000 + np.arange(len(groups))
    meta = pd.DataFrame({
        "id": ids, "articleType": np.array(["Jeans", "Shirts", "Watches"])[types],
        "baseColour": np.array(["Black", "Blue"])[colours], "gender": np.array(["Men", "Women"])[genders],
        "usage": "Casual", "season": "Summer"})
    rng = np.random.default_rng(0)

    def vectors(group_of_row):
        v = np.eye(12)[group_of_row] + rng.normal(size=(len(group_of_row), 12)) * 1e-3
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
    return ids, meta, groups, vectors


def test_slug_makes_tracker_safe_names():
    assert slug("Recall@10") == "recall_at_10" and slug("nDCG@10") == "ndcg_at_10" and slug("MRR") == "mrr"


def test_top_k_matches_brute_force_and_is_sorted():
    sims = np.random.default_rng(1).normal(size=(7, 40))
    expected = np.argsort(-sims, axis=1)[:, :10]
    assert np.array_equal(top_k(sims, 10), expected)
    assert top_k(sims, 100).shape == (7, 40)                         # k larger than the gallery is clamped


def test_perfect_vectors_score_one_on_the_attribute_rules():
    ids, meta, groups, vectors = make_world()
    retriever = ValRetriever(ids, [f"c{i}" for i in ids], meta=meta)
    out = retriever.score(vectors(groups), vectors(groups))          # every query points at its own group
    for rule in ("attribute", "attribute_core"):
        for metric in ("Recall@5", "Recall@10", "MRR", "nDCG@10"):
            assert out[f"val_{rule}_{slug(metric)}"] == pytest.approx(1.0), (rule, metric)
    assert 0.0 <= out["val_exact_item_recall_at_10"] <= 1.0


def test_vectors_of_the_wrong_group_score_zero():
    ids, meta, groups, vectors = make_world()
    wrong = ((groups % 3 + 1) % 3) + 3 * (1 - (groups // 3) % 2) + 6 * (1 - (groups // 6) % 2)   # all three labels differ
    out = ValRetriever(ids, [f"c{i}" for i in ids], meta=meta).score(vectors(groups), vectors(wrong))
    assert out["val_attribute_recall_at_10"] == 0.0 and out["val_attribute_core_recall_at_10"] == 0.0
    assert out["val_exact_item_recall_at_10"] == 0.0


def test_headline_alias_follows_the_chosen_rule():
    ids, meta, groups, vectors = make_world()
    captions = [f"c{i}" for i in ids]
    for headline in ("attribute", "attribute_core"):
        out = ValRetriever(ids, captions, meta=meta, headline=headline).score(vectors(groups), vectors(groups))
        assert out["val_recall_at_10"] == out[f"val_{headline}_recall_at_10"]
        assert out["val_mrr"] == out[f"val_{headline}_mrr"]


def test_every_metric_name_is_present_once():
    ids, meta, groups, vectors = make_world()
    out = ValRetriever(ids, [f"c{i}" for i in ids], meta=meta).score(vectors(groups), vectors(groups))
    assert len(out) == len(RULES) * len(METRICS) + len(METRICS)                  # 12 per-rule + 4 headline aliases
    assert all(isinstance(v, float) for v in out.values()) and all(0 <= v <= 1 for v in out.values())
    assert not any("@" in k for k in out)                                         # safe for MLflow


def test_bad_inputs_are_rejected():
    ids, meta, *_ = make_world()
    with pytest.raises(ValueError, match="headline"):
        ValRetriever(ids, [f"c{i}" for i in ids], meta=meta, headline="nonsense")
    with pytest.raises(ValueError, match="one caption"):
        ValRetriever(ids, ["only one"], meta=meta)
    with pytest.raises(ValueError, match="same order"):
        ValRetriever(ids[::-1], [f"c{i}" for i in ids], meta=meta)
