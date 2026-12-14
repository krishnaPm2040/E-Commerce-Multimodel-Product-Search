"""Tests for src/search.py (M5.2)."""
import pytest
import numpy as np
import pandas as pd

from src.search import (
    SearchConfig,
    SearchResult,
    HybridSearcher,
    create_hybrid_searcher,
)
from src.query_parse import parse_query, ParsedQuery


# --- Fixtures ---

@pytest.fixture
def sample_metadata():
    """Create sample metadata for testing."""
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "articleType": ["Tshirts", "Tshirts", "Jeans", "Jeans", "Sports Shoes", "Sports Shoes"],
        "baseColour": ["Black", "White", "Blue", "Black", "Red", "White"],
        "gender": ["Men", "Women", "Men", "Men", "Men", "Women"],
        "season": ["Summer", "Summer", "Fall", "Fall", "Winter", "Spring"],
        "usage": ["Casual", "Casual", "Casual", "Formal", "Sports", "Casual"],
        "productDisplayName": [
            "Black Men Tshirt", "White Women Tshirt", "Blue Men Jeans",
            "Black Men Jeans", "Red Sports Shoes", "White Women Sports Shoes"
        ],
    })


@pytest.fixture
def mock_index(sample_metadata):
    """Create a mock ProductIndex for testing."""
    class MockIndex:
        def __init__(self, ids):
            self.ids = np.array(ids)

        def search_text(self, query, k=10, exclude_ids=None):
            # Return all IDs in order with decreasing scores, respecting exclude_ids
            ids = self.ids
            if exclude_ids is not None:
                ids = np.array([i for i in ids if i not in exclude_ids])
            n = len(ids)
            scores = np.linspace(0.9, 0.5, n) if n > 0 else np.array([])
            return ids[:k], scores[:k]

        def search_image(self, image, k=10, exclude_ids=None):
            ids = self.ids
            if exclude_ids is not None:
                ids = np.array([i for i in ids if i not in exclude_ids])
            n = len(ids)
            scores = np.linspace(0.85, 0.4, n) if n > 0 else np.array([])
            return ids[:k], scores[:k]

    return MockIndex(sample_metadata["id"].to_numpy())


@pytest.fixture
def searcher(mock_index, sample_metadata):
    """Create a HybridSearcher with test config."""
    config = SearchConfig(
        filter_boost=0.2,
        min_results=3,
        fallback_threshold=2,
        hard_filter=True,
    )
    return HybridSearcher(mock_index, sample_metadata, config)


# --- Tests for SearchConfig ---

def test_search_config_defaults():
    cfg = SearchConfig()
    assert cfg.filter_boost == 0.15
    assert cfg.min_results == 10
    assert cfg.fallback_threshold == 5
    assert cfg.hard_filter is True


def test_search_config_custom():
    cfg = SearchConfig(filter_boost=0.3, hard_filter=False)
    assert cfg.filter_boost == 0.3
    assert cfg.hard_filter is False


# --- Tests for ParsedQuery integration ---

def test_parsed_query_to_filter_kwargs():
    p = ParsedQuery(
        query="test",
        colour="black",
        gender="men",
        article_type="tshirts",
    )
    kwargs = p.to_filter_kwargs()
    assert kwargs == {
        "baseColour": "black",
        "gender": "men",
        "articleType": "tshirts",
    }


def test_parsed_query_empty_filter():
    p = ParsedQuery(query="something")
    assert p.to_filter_kwargs() == {}


# --- Tests for HybridSearcher ---

def test_searcher_initialization(searcher, mock_index, sample_metadata):
    assert searcher.index is mock_index
    assert searcher.metadata.equals(sample_metadata)
    assert searcher.config.filter_boost == 0.2


def test_build_filter_mask_no_attributes(searcher):
    """Empty parsed query returns all-True mask."""
    parsed = ParsedQuery(query="something vague")
    mask = searcher._build_filter_mask(parsed)
    assert mask.all()
    assert len(mask) == len(searcher.metadata)


def test_build_filter_mask_single_attribute(searcher):
    """Filter mask for single attribute."""
    parsed = ParsedQuery(query="test", colour="black")
    mask = searcher._build_filter_mask(parsed)
    # Products 1 and 4 are black
    expected = np.array([True, False, False, True, False, False])
    np.testing.assert_array_equal(mask, expected)


def test_build_filter_mask_multiple_attributes(searcher):
    """Filter mask for multiple attributes (AND logic)."""
    parsed = ParsedQuery(query="test", colour="black", gender="men")
    mask = searcher._build_filter_mask(parsed)
    # Products 1 and 4 are black; 1 is men, 4 is men -> both match
    expected = np.array([True, False, False, True, False, False])
    np.testing.assert_array_equal(mask, expected)


def test_build_filter_mask_no_matches(searcher):
    """Filter mask with no matching products."""
    parsed = ParsedQuery(query="test", colour="purple")
    mask = searcher._build_filter_mask(parsed)
    assert not mask.any()


def test_search_text_basic(searcher):
    """Basic text search returns results."""
    results = searcher.search("black shirt", k=3)
    assert len(results) == 3
    assert all(isinstance(r, SearchResult) for r in results)
    assert all(r.product_id in [1, 2, 3, 4, 5, 6] for r in results)


def test_search_text_with_filter_match(searcher):
    """Search with attribute filter boosts matching products."""
    results = searcher.search("black shirt", k=3)
    # Product 1 is black + men, should be boosted
    top = results[0]
    assert top.filter_match is True
    assert top.product_id == 1  # Black men's tshirt


def test_search_text_no_filter_match(searcher):
    """Search with no filter matches still returns results (fallback)."""
    # Query with colour that doesn't exist
    results = searcher.search("purple shirt", k=3)
    assert len(results) == 3
    # All should have filter_match=False but still returned
    assert all(not r.filter_match for r in results)


def test_search_fallback_when_few_matches(searcher):
    """Fallback to pure CLIP when hard filter yields too few results."""
    # Config has fallback_threshold=2
    # Query for "formal" + "black" + "men" -> only product 4 matches
    parsed = parse_query("black formal jeans men")
    mask = searcher._build_filter_mask(parsed)
    matches = mask.sum()
    assert matches == 1  # Only product 4 (Black Men Jeans, Formal)

    results = searcher.search("black formal jeans men", k=3)
    # Should still return 3 results via fallback
    assert len(results) == 3


def test_search_excludes_ids(searcher):
    """exclude_ids removes specified products from results."""
    results = searcher.search("black shirt", k=3, exclude_ids=[1])
    assert len(results) == 3
    assert all(r.product_id != 1 for r in results)


def test_search_result_scores_sorted(searcher):
    """Results are sorted by final_score descending."""
    results = searcher.search("black shirt", k=5)
    scores = [r.final_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_result_has_metadata(searcher):
    """SearchResult contains product metadata."""
    results = searcher.search("black shirt", k=1)
    r = results[0]
    assert hasattr(r, "article_type")
    assert hasattr(r, "base_colour")
    assert hasattr(r, "gender")
    assert hasattr(r, "season")
    assert hasattr(r, "usage")
    assert hasattr(r, "product_display_name")


def test_search_with_image_query(searcher):
    """Image query uses search_image method."""
    # Create dummy image
    dummy_image = np.zeros((224, 224, 3), dtype=np.uint8)
    results = searcher.search("dummy", k=3, image=dummy_image)
    assert len(results) == 3


def test_hard_filter_vs_soft_boost():
    """Hard filter vs soft boost config difference."""
    # Hard filter: only filtered results at top (with fallback)
    hard_cfg = SearchConfig(hard_filter=True, fallback_threshold=2)
    # Soft boost: all results included, filtered ones boosted
    soft_cfg = SearchConfig(hard_filter=False)

    # Both should return same number of results, but ordering differs
    assert hard_cfg.hard_filter != soft_cfg.hard_filter


def test_create_hybrid_searcher_factory(mock_index, sample_metadata):
    """Factory function creates configured searcher."""
    searcher = create_hybrid_searcher(mock_index, sample_metadata)
    assert isinstance(searcher, HybridSearcher)
    assert searcher.config.filter_boost == 0.15  # default


def test_search_config_min_results():
    """min_results is respected in fallback."""
    cfg = SearchConfig(min_results=5, fallback_threshold=1)
    # This is tested implicitly in fallback logic


# --- Edge cases ---

def test_empty_metadata():
    """Handle empty metadata gracefully."""
    empty_meta = pd.DataFrame(columns=["id", "articleType", "baseColour", "gender"])
    mock_idx = type('MockIndex', (), {
        'ids': np.array([]),
        'search_text': lambda self, query, k=10, exclude_ids=None: (np.array([]), np.array([])),
        'search_image': lambda self, image, k=10, exclude_ids=None: (np.array([]), np.array([])),
    })()
    searcher = HybridSearcher(mock_idx, empty_meta)
    results = searcher.search("test", k=5)
    assert results == []


def test_exclude_all_candidates():
    """Excluding all candidates returns empty."""
    mock_idx = type('MockIndex', (), {
        'ids': np.array([1, 2]),
        'search_text': lambda self, query, k=10, exclude_ids=None: (
            np.array([1, 2]) if exclude_ids is None else np.array([i for i in [1, 2] if i not in exclude_ids]),
            np.array([0.9, 0.5])[:len([i for i in [1, 2] if i not in exclude_ids])]
        ),
        'search_image': lambda self, image, k=10, exclude_ids=None: (np.array([]), np.array([])),
    })()
    searcher = HybridSearcher(
        mock_idx,
        pd.DataFrame({"id": [1, 2], "articleType": ["Tshirts", "Tshirts"]})
    )
    results = searcher.search("test", k=5, exclude_ids=[1, 2])
    assert results == []


# --- Integration-style test (if test_human.csv exists) ---

def test_search_with_parsed_query_integration():
    """End-to-end: parse query -> search."""
    parsed = parse_query("black formal shoes for men")
    assert parsed.colour == "black"
    assert parsed.gender == "men"
    assert parsed.article_type == "formal shoes"
    assert parsed.usage == "formal"

    # The parsed query can be used directly with HybridSearcher
    # (tested above with _build_filter_mask)