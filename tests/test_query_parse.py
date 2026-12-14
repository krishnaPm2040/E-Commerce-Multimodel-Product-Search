"""Tests for src/query_parse.py (M5.1)."""
import pytest

from src.query_parse import (
    parse_query,
    parse_queries,
    ParsedQuery,
    COLOURS,
    GENDERS,
    ARTICLE_TYPES,
)


def test_basic_colour_extraction():
    """Extract single colour from query."""
    p = parse_query("black dress")
    assert p.colour == "black"
    assert p.article_type is None  # "dress" not in vocab


def test_multiword_colour():
    """Extract multi-word colour like 'navy blue'."""
    p = parse_query("navy blue shirt")
    assert p.colour == "navy blue"


def test_colour_priority_longest_match():
    """Longest colour match wins (e.g., 'turquoise blue' not 'blue')."""
    p = parse_query("turquoise blue jeans")
    assert p.colour == "turquoise blue"


def test_gender_extraction():
    """Extract gender from various forms."""
    assert parse_query("black dress for women").gender == "women"
    assert parse_query("men's black shoes").gender == "men"
    assert parse_query("unisex watch").gender == "unisex"
    assert parse_query("boys blue shirt").gender == "boys"
    assert parse_query("girls pink top").gender == "girls"
    assert parse_query("ladies handbag").gender == "women"


def test_article_type_extraction():
    """Extract article type from query."""
    p = parse_query("black running shoes")
    assert p.article_type == "running shoes"


def test_season_extraction():
    """Extract season from query."""
    assert parse_query("summer dress").season == "summer"
    assert parse_query("winter jacket").season == "winter"
    assert parse_query("autumn coat").season == "fall"  # autumn -> fall


def test_usage_extraction():
    """Extract usage/occasion from query."""
    assert parse_query("formal shirt for office").usage == "formal"
    assert parse_query("casual shoes for men").usage == "casual"
    assert parse_query("gym clothes").usage == "gym"


def test_multiple_attributes():
    """Query with multiple attributes extracts all."""
    p = parse_query("black formal shoes for men")
    assert p.colour == "black"
    assert p.usage == "formal"
    assert p.gender == "men"
    assert p.article_type == "formal shoes"


def test_no_attributes():
    """Vague query returns empty attributes."""
    p = parse_query("something nice")
    assert p.is_empty() is True


def test_parse_queries_batch():
    """parse_queries handles list input."""
    queries = ["black shoes", "red dress", "blue jeans"]
    results = parse_queries(queries)
    assert len(results) == 3
    assert results[0].colour == "black"
    assert results[1].colour == "red"
    assert results[2].colour == "blue"


def test_parsed_query_to_filter_kwargs():
    """to_filter_kwargs produces correct dict for metadata.match_mask."""
    p = parse_query("black running shoes for men")
    kwargs = p.to_filter_kwargs()
    assert kwargs == {
        "baseColour": "black",
        "gender": "men",
        "articleType": "running shoes",
    }


def test_parsed_query_is_empty():
    """is_empty correctly identifies empty parses."""
    assert parse_query("something").is_empty() is True
    assert parse_query("black").is_empty() is False


def test_colour_vocab_completeness():
    """Vocab contains expected colours."""
    assert "black" in COLOURS
    assert "navy blue" in COLOURS
    assert "turquoise blue" in COLOURS
    assert "coffee brown" in COLOURS
    assert "grey melange" in COLOURS


def test_gender_vocab():
    assert "men" in GENDERS
    assert "women" in GENDERS
    assert "unisex" in GENDERS


def test_article_type_vocab():
    assert "sports shoes" in ARTICLE_TYPES
    assert "formal shoes" in ARTICLE_TYPES
    assert "tshirts" in ARTICLE_TYPES


def test_case_insensitive():
    """Matching is case-insensitive."""
    p1 = parse_query("BLACK DRESS")
    p2 = parse_query("black dress")
    assert p1.colour == p2.colour == "black"


def test_punctuation_handled():
    """Punctuation doesn't break matching."""
    p = parse_query("black, dress! for men?")
    assert p.colour == "black"
    assert p.gender == "men"


def test_possessive_gender():
    """Handle possessive forms like 'men's', 'women's'."""
    assert parse_query("men's shoes").gender == "men"
    assert parse_query("women's dress").gender == "women"


def test_autumn_to_fall_mapping():
    """'autumn' maps to 'fall'."""
    p = parse_query("autumn jacket")
    assert p.season == "fall"


# Integration test with test_human.csv (if available)
def test_evaluate_parser_smoke():
    """Smoke test that evaluate_parser runs without error."""
    from src.query_parse import evaluate_parser
    try:
        results = evaluate_parser("data/test_human.csv")
        assert "overall" in results
        assert 0 <= results["overall"] <= 1
        for k in ["gender_acc", "articleType_acc", "baseColour_acc", "season_acc", "usage_acc"]:
            assert k in results
    except FileNotFoundError:
        pytest.skip("test_human.csv not available in test environment")