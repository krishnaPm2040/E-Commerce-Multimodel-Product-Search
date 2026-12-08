"""M2.3 - Retrieval metrics: Recall@K, MRR, nDCG@K, plus the 'what counts as a hit' rules.

How it fits together
--------------------
1. Search gives, for each query, a ranked list of product ids        (src/index.py)
2. A matching rule turns that list into hits (1) and misses (0):
       attribute_relevance(...)  hit = product has the required attributes  (text queries)
       exact_relevance(...)      hit = it is the one right product          (image queries)
3. The metric functions score the 0/1 lists.

Use the SAME rule and the SAME functions for every approach you compare (Excel rule 3).

Definitions (binary relevance, rank 1 = best)
---------------------------------------------
Recall@K   share of queries with at least one hit in the top K. This is the "hit rate".
           An attribute query can have thousands of correct products, so "found / all correct"
           would be tiny for every system; with one correct product it equals normal recall.
MRR        mean of 1 / (rank of the first hit); 0 if no hit in the returned list (top 10).
nDCG@K     DCG / ideal DCG, DCG = sum over ranks i of hit_i / log2(i + 1). Ideal = all
           min(n_relevant, K) correct products at the top. Needs n_relevant per query.
Precision@K  share of the top K that are hits (extra, not required by the Excel).
"""
import numpy as np

from src import config
from src.metadata import match_mask


# ------------------------------------------------------------------ hits
def attribute_relevance(retrieved_ids, rules, meta):
    """Mark hits by attributes. Returns (hits (n, k) of 0/1, n_relevant (n,)).

    retrieved_ids: (n, k) product ids from the search, best first
    rules: one dict per query, e.g. {"gender": "Women", "articleType": "Dresses", "baseColour": "Red"}
           Values are matched case-insensitively; a list means "any of these"
           (e.g. gender=["Men", "Unisex"]); None is ignored.
    meta:  metadata table with an `id` column (from src.metadata.load_metadata)
    n_relevant: how many catalogue products satisfy each rule (needed for nDCG).
    """
    retrieved = np.asarray(retrieved_ids)
    if retrieved.ndim != 2 or len(rules) != len(retrieved):
        raise ValueError("need a 2-D array of retrieved ids and exactly one rule per query")
    all_ids = meta["id"].to_numpy()

    cache, lowered = {}, {}                           # lowered: lower-cased columns, computed once
    hits = np.zeros(retrieved.shape, dtype=np.int8)
    n_relevant = np.zeros(len(retrieved), dtype=np.int64)
    for i, rule in enumerate(rules):
        wanted = {c: v for c, v in rule.items() if v is not None}
        if not wanted:
            raise ValueError(f"query {i} has an empty rule: it would count every product as correct")
        key = repr(sorted((c, v if isinstance(v, str) else tuple(v)) for c, v in wanted.items()))
        if key not in cache:
            cache[key] = all_ids[match_mask(meta, lowered=lowered, **wanted)]
        correct_ids = cache[key]
        if len(correct_ids) == 0:
            raise ValueError(f"query {i}: no product in the catalogue matches {wanted}")
        hits[i] = np.isin(retrieved[i], correct_ids)
        n_relevant[i] = len(correct_ids)
    return hits, n_relevant


def exact_relevance(retrieved_ids, target_ids):
    """Mark hits when only one product is correct. Returns (hits (n, k), n_relevant (n,) = 1)."""
    retrieved, target = np.asarray(retrieved_ids), np.asarray(target_ids)
    if retrieved.ndim != 2 or len(target) != len(retrieved):
        raise ValueError("need a 2-D array of retrieved ids and one target id per query")
    return (retrieved == target[:, None]).astype(np.int8), np.ones(len(target), dtype=np.int64)


# --------------------------------------------------------- per-query metrics
def _check_hits(hits, k):
    hits = np.asarray(hits)
    if hits.ndim != 2:
        raise ValueError(f"hits must be 2-D (queries x ranks), got shape {hits.shape}")
    if not np.isin(hits, (0, 1)).all():
        raise ValueError("hits must contain only 0 and 1")
    if k < 1 or k > hits.shape[1]:
        raise ValueError(f"k={k} but each query has only {hits.shape[1]} results")
    return hits.astype(np.float64)


def recall_at_k(hits, k):
    """Per query: 1.0 if at least one hit in the top k, else 0.0."""
    return (_check_hits(hits, k)[:, :k].sum(axis=1) > 0).astype(np.float64)


def precision_at_k(hits, k):
    """Per query: share of the top k that are hits."""
    return _check_hits(hits, k)[:, :k].mean(axis=1)


def reciprocal_rank(hits, k=config.NDCG_K):
    """Per query: 1 / rank of the first hit in the top k; 0.0 if none."""
    top = _check_hits(hits, k)[:, :k]
    first = top.argmax(axis=1)                       # index of the first 1 (0 if there is none)
    return np.where(top.any(axis=1), 1.0 / (first + 1), 0.0)


def ndcg_at_k(hits, n_relevant, k=config.NDCG_K):
    """Per query nDCG@k with binary hits. n_relevant = correct products in the whole catalogue."""
    top = _check_hits(hits, k)[:, :k]
    n_relevant = np.asarray(n_relevant)
    if len(n_relevant) != len(top):
        raise ValueError("need one n_relevant value per query")
    if (n_relevant < 1).any():
        raise ValueError("every query needs at least one correct product in the catalogue")
    if (top.sum(axis=1) > n_relevant).any():
        raise ValueError("a query has more hits than n_relevant: the hits and the rule disagree")
    discounts = 1.0 / np.log2(np.arange(2, k + 2))   # ranks 1..k -> 1/log2(rank+1)
    dcg = (top * discounts).sum(axis=1)
    ideal = np.concatenate([[0.0], np.cumsum(discounts)])[np.minimum(n_relevant, k).astype(int)]
    return dcg / ideal


# ----------------------------------------------------------------- summary
def per_query_metrics(hits, n_relevant, ks=config.RECALL_KS, ndcg_k=config.NDCG_K):
    """All metrics for every query (use it to find failures in the error analysis, M5.4)."""
    out = {f"Recall@{k}": recall_at_k(hits, k) for k in ks}
    out["MRR"] = reciprocal_rank(hits, ndcg_k)
    out[f"nDCG@{ndcg_k}"] = ndcg_at_k(hits, n_relevant, ndcg_k)
    return out


def evaluate(hits, n_relevant, ks=config.RECALL_KS, ndcg_k=config.NDCG_K):
    """Average of every metric over all queries, plus the number of queries."""
    scores = {name: float(v.mean()) for name, v in per_query_metrics(hits, n_relevant, ks, ndcg_k).items()}
    scores["n_queries"] = int(len(hits))
    return scores
