"""Tests for src/metrics.py. Every expected number below was worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from src.embed import l2_normalize
from src.index import ProductIndex
from src.metrics import (
    attribute_relevance,
    evaluate,
    exact_relevance,
    ndcg_at_k,
    per_query_metrics,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

# three queries, 10 ranked results each (1 = hit)
#   A: first hit at rank 3     B: first hit at rank 7     C: no hit
HITS = np.array([
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
])


# ---------------------------------------------------------------- Recall@K
def test_recall_at_5_and_10_by_hand():
    assert list(recall_at_k(HITS, 5)) == [1, 0, 0]       # A found by rank 5; B only at rank 7
    assert list(recall_at_k(HITS, 10)) == [1, 1, 0]
    assert recall_at_k(HITS, 5).mean() == pytest.approx(1 / 3)
    assert recall_at_k(HITS, 10).mean() == pytest.approx(2 / 3)


def test_recall_counts_a_query_once_even_with_many_hits():
    assert list(recall_at_k(np.ones((1, 10)), 5)) == [1.0]


# --------------------------------------------------------------------- MRR
def test_mrr_by_hand():
    assert reciprocal_rank(HITS, 10) == pytest.approx([1 / 3, 1 / 7, 0.0])
    assert reciprocal_rank(HITS, 10).mean() == pytest.approx((1 / 3 + 1 / 7) / 3)


def test_mrr_ignores_hits_after_the_cutoff():
    assert reciprocal_rank(HITS, 5)[1] == 0.0            # B's hit is at rank 7


def test_mrr_uses_only_the_first_hit():
    assert reciprocal_rank(np.array([[0, 1, 1, 1, 0]]), 5)[0] == pytest.approx(0.5)


# -------------------------------------------------------------------- nDCG
def test_ndcg_single_correct_product_by_hand():
    # one correct product (n_relevant=1): hit at rank 3 -> (1/log2(4)) / 1 = 0.5
    assert ndcg_at_k(HITS, [1, 1, 1], 10) == pytest.approx([0.5, 1 / np.log2(8), 0.0])


def test_ndcg_perfect_ranking_is_one():
    ones = np.ones((2, 10))
    assert ndcg_at_k(ones, [50, 10], 10) == pytest.approx([1.0, 1.0])   # ideal = all 10 slots hits


def test_ndcg_with_several_correct_products_by_hand():
    # 3 correct products exist; only one found, at rank 2.
    # DCG = 1/log2(3) = 0.6309; ideal = 1 + 1/log2(3) + 1/log2(4) = 2.1309; ratio = 0.2961
    hits = np.array([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0]])
    assert ndcg_at_k(hits, [3], 10)[0] == pytest.approx(0.2961, abs=1e-4)
    # hits at ranks 1 and 3, 2 correct exist: DCG = 1 + 0.5; ideal = 1 + 0.6309 -> 0.9197
    hits = np.array([[1, 0, 1, 0, 0, 0, 0, 0, 0, 0]])
    assert ndcg_at_k(hits, [2], 10)[0] == pytest.approx(0.9197, abs=1e-4)


def test_earlier_hit_scores_higher():
    early = np.array([[1, 0, 0, 0, 0]]); late = np.array([[0, 0, 0, 0, 1]])
    assert reciprocal_rank(early, 5)[0] > reciprocal_rank(late, 5)[0]
    assert ndcg_at_k(early, [1], 5)[0] > ndcg_at_k(late, [1], 5)[0]


def test_precision_by_hand():
    assert precision_at_k(HITS, 10) == pytest.approx([0.1, 0.1, 0.0])


# ------------------------------------------------------------ evaluate()
def test_evaluate_by_hand():
    scores = evaluate(HITS, [1, 1, 1])
    assert scores["Recall@5"] == pytest.approx(1 / 3)
    assert scores["Recall@10"] == pytest.approx(2 / 3)
    assert scores["MRR"] == pytest.approx((1 / 3 + 1 / 7) / 3)
    assert scores["nDCG@10"] == pytest.approx((0.5 + 0.3333333 + 0.0) / 3, abs=1e-6)
    assert scores["n_queries"] == 3


def test_perfect_system_scores_one_everywhere():
    scores = evaluate(np.ones((4, 10)), [100] * 4)
    assert all(scores[m] == pytest.approx(1.0) for m in ("Recall@5", "Recall@10", "MRR", "nDCG@10"))


def test_total_failure_scores_zero_everywhere():
    scores = evaluate(np.zeros((4, 10)), [100] * 4)
    assert all(scores[m] == 0.0 for m in ("Recall@5", "Recall@10", "MRR", "nDCG@10"))


def test_per_query_metrics_lets_you_find_the_failures():
    q = per_query_metrics(HITS, [1, 1, 1])
    assert list(np.where(q["Recall@10"] == 0)[0]) == [2]     # query C failed


# ------------------------------------------------------------ bad input
def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k(np.array([[0, 2, 0]]), 3)                # not 0/1
    with pytest.raises(ValueError):
        recall_at_k(HITS, 11)                                # only 10 results per query
    with pytest.raises(ValueError):
        recall_at_k(np.array([0, 1, 0]), 2)                  # not 2-D
    with pytest.raises(ValueError):
        ndcg_at_k(HITS, [1, 1, 0], 10)                       # a query with 0 correct products
    with pytest.raises(ValueError):
        ndcg_at_k(np.ones((1, 10)), [3], 10)                 # 10 hits but only 3 exist
    with pytest.raises(ValueError):
        ndcg_at_k(HITS, [1, 1], 10)                          # one n_relevant per query


# ------------------------------------------------------ what counts as a hit
@pytest.fixture
def meta():
    return pd.DataFrame({
        "id":          [1, 2, 3, 4, 5, 6],
        "gender":      ["Women", "Women", "Women", "Men", "Women", "Unisex"],
        "articleType": ["Dresses", "Dresses", "Dresses", "Tshirts", "Tops", "Dresses"],
        "baseColour":  ["Red", "Blue", "Red", "Red", "Red", "Red"],
    })


def test_attribute_hits_by_hand(meta):
    rule = {"gender": "Women", "articleType": "Dresses", "baseColour": "Red"}   # correct: ids 1 and 3
    hits, n_rel = attribute_relevance([[1, 2, 3, 4, 5]], [rule], meta)
    assert hits.tolist() == [[1, 0, 1, 0, 0]]
    assert n_rel.tolist() == [2]


def test_attribute_rule_is_case_insensitive_and_accepts_lists(meta):
    hits, n_rel = attribute_relevance([[1, 2, 3, 4, 6]],
                                      [{"gender": "women", "articleType": "dresses", "baseColour": ["RED", "blue"]}], meta)
    assert hits.tolist() == [[1, 1, 1, 0, 0]] and n_rel.tolist() == [3]
    hits, _ = attribute_relevance([[1, 4, 6]], [{"articleType": "Dresses", "gender": ["Women", "Unisex"]}], meta)
    assert hits.tolist() == [[1, 0, 1]]                      # Unisex counted only because the rule says so


def test_none_in_a_rule_is_ignored(meta):
    _, n_rel = attribute_relevance([[1, 2]], [{"articleType": "Dresses", "baseColour": None}], meta)
    assert n_rel.tolist() == [4]                             # all four dresses, any colour


def test_unclear_rules_are_rejected(meta):
    with pytest.raises(ValueError):
        attribute_relevance([[1, 2]], [{}], meta)                                  # matches everything
    with pytest.raises(ValueError):
        attribute_relevance([[1, 2]], [{"articleType": "Hats"}], meta)             # matches nothing
    with pytest.raises(KeyError):
        attribute_relevance([[1, 2]], [{"colour": "Red"}], meta)                   # misspelt column
    with pytest.raises(ValueError):
        attribute_relevance([[1, 2]], [{"gender": "Men"}, {"gender": "Women"}], meta)   # rules != queries


def test_exact_item_hits_by_hand():
    hits, n_rel = exact_relevance([[5, 9, 3], [1, 2, 3]], [9, 4])
    assert hits.tolist() == [[0, 1, 0], [0, 0, 0]]
    assert n_rel.tolist() == [1, 1]
    assert evaluate(np.pad(hits, ((0, 0), (0, 7))), n_rel, ks=(5, 10))["Recall@5"] == 0.5


# ------------------------------------------- search -> hits -> scores (glue)
def test_search_to_score_pipeline(meta):
    """Products 1,2,3,6 are dresses (vector direction 0); 4 is a tshirt (1); 5 a top (2)."""
    direction = np.array([0, 0, 0, 1, 2, 0])
    emb = l2_normalize(np.eye(3)[direction] + 0.01 * np.random.default_rng(0).normal(size=(6, 3)))
    pi = ProductIndex(emb, meta["id"].to_numpy())
    query = np.eye(3)[[0]]                                   # "a dress"
    found, _ = pi.search_vectors(query, k=5)
    hits, n_rel = attribute_relevance(found, [{"articleType": "Dresses"}], meta)
    assert hits[0, :4].tolist() == [1, 1, 1, 1]              # all four dresses ranked first
    scores = evaluate(hits, n_rel, ks=(1, 5), ndcg_k=5)
    assert scores["Recall@1"] == 1.0 and scores["MRR"] == 1.0 and scores["nDCG@5"] == pytest.approx(1.0)
