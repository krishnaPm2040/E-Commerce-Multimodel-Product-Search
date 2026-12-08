"""Tests for src/index.py. Fake encoders are used, so no CLIP download is needed."""
import numpy as np
import pytest
from PIL import Image

from src.embed import l2_normalize
from src.index import ProductIndex, build_index, check_index, measure_latency


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    emb = l2_normalize(rng.normal(size=(500, 64)))
    ids = np.arange(1000, 1500)
    return emb, ids


def test_product_finds_itself_first(data):
    emb, ids = data
    pi = ProductIndex(emb, ids)
    found, scores = pi.search_vectors(emb[[3, 77]], k=5)
    assert list(found[:, 0]) == [1003, 1077]
    assert np.allclose(scores[:, 0], 1.0, atol=1e-4)


def test_scores_are_sorted_best_first(data):
    emb, ids = data
    _, scores = ProductIndex(emb, ids).search_vectors(emb[:10], k=20)
    assert (np.diff(scores, axis=1) <= 1e-6).all()


def test_matches_brute_force_numpy(data):
    emb, ids = data
    q = l2_normalize(np.random.default_rng(1).normal(size=(5, 64)))
    found, _ = ProductIndex(emb, ids).search_vectors(q, k=10)
    expected = ids[np.argsort(-(q @ emb.T), axis=1)[:, :10]]
    assert np.array_equal(found, expected)


def test_text_search_uses_encoder_and_normalises(data):
    emb, ids = data
    fake_text = lambda texts: np.stack([emb[42] * 5.0 for _ in texts])   # un-normalised on purpose
    pi = ProductIndex(emb, ids, encode_text=fake_text)
    found, scores = pi.search_text("red dress", k=3)
    assert found.shape == (1, 3) and found[0, 0] == 1042
    assert np.isclose(scores[0, 0], 1.0, atol=1e-4)


def test_image_search_can_exclude_the_query_itself(data):
    emb, ids = data
    fake_img = lambda images: np.stack([emb[10] for _ in images])
    pi = ProductIndex(emb, ids, encode_image=fake_img)
    img = Image.new("RGB", (8, 8))
    with_self, _ = pi.search_image(img, k=5)
    without, scores = pi.search_image(img, k=5, exclude_ids=[1010])
    assert with_self[0, 0] == 1010
    assert 1010 not in without[0] and without.shape == (1, 5)
    assert scores[0, 0] < 1.0


def test_exclude_when_query_not_in_top_k_still_returns_k(data):
    emb, ids = data
    pi = ProductIndex(emb, ids)
    found, _ = pi.search_vectors(emb[[0]], k=4, exclude_ids=[1499])   # far-away id
    assert found.shape == (1, 4)


def test_k_larger_than_catalogue_is_clamped(data):
    emb, ids = data
    found, _ = ProductIndex(emb, ids).search_vectors(emb[:2], k=10_000)
    assert found.shape == (2, 500)
    found, _ = ProductIndex(emb, ids).search_vectors(emb[:2], k=10_000, exclude_ids=[1000, 1001])
    assert found.shape == (2, 499)


def test_missing_encoder_gives_clear_error(data):
    emb, ids = data
    pi = ProductIndex(emb, ids)
    with pytest.raises(RuntimeError, match="text encoder"):
        pi.search_text("x")
    with pytest.raises(RuntimeError, match="image encoder"):
        pi.search_image(Image.new("RGB", (4, 4)))


def test_bad_inputs_are_rejected(data):
    emb, ids = data
    with pytest.raises(ValueError):
        ProductIndex(emb * 2, ids)                    # not normalised
    with pytest.raises(ValueError):
        ProductIndex(emb, ids[:-1])                   # ids and vectors differ in length
    pi = ProductIndex(emb, ids)
    with pytest.raises(ValueError):
        pi.search_vectors(np.ones((1, 10)))           # wrong dimension
    with pytest.raises(ValueError):
        pi.search_vectors(emb[:2], exclude_ids=[1])   # one exclude id per query


def test_check_index(data):
    emb, ids = data
    assert check_index(ProductIndex(emb, ids))


def test_search_is_fast_on_catalogue_sized_index():
    """Done-when: results in < 100 ms, tested at the real size (44,441 x 512)."""
    rng = np.random.default_rng(0)
    emb = l2_normalize(rng.normal(size=(44441, 512)))
    pi = ProductIndex(emb, np.arange(44441))
    q = emb[:1]
    stats = measure_latency(lambda: pi.search_vectors(q, k=10), repeats=30)
    assert stats["median_ms"] < 100, stats
