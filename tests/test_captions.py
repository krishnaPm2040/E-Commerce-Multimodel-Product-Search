"""Tests for src/captions.py."""
import pandas as pd

from src.captions import build_caption, build_captions


def test_full_caption():
    row = {"baseColour": "Navy Blue", "gender": "Men", "usage": "Casual",
           "articleType": "Tshirts", "season": "Summer"}
    assert build_caption(row) == "navy blue men casual t-shirt for summer"


def test_missing_parts_are_skipped():
    row = {"baseColour": None, "gender": "Women", "usage": "NA",
           "articleType": "Handbags", "season": float("nan")}
    assert build_caption(row) == "women handbags"


def test_every_product_gets_a_caption():
    df = pd.DataFrame({
        "id": [1, 2],
        "baseColour": ["Black", None],
        "gender": ["Men", "Unisex"],
        "usage": ["Sports", None],
        "articleType": ["Sports Shoes", "Backpacks"],
        "season": ["Fall", None],
    })
    out = build_captions(df)
    assert list(out.columns) == ["id", "caption"]
    assert len(out) == 2
    assert out["caption"].str.len().min() > 0


def test_usage_word_not_repeated():
    row = {"baseColour": "White", "gender": "Men", "usage": "Sports",
           "articleType": "Sports Shoes", "season": "Summer"}
    assert build_caption(row) == "white men sports shoes for summer"


def test_two_word_usage_not_repeated():
    row = {"baseColour": "Tan", "gender": "Men", "usage": "Smart Casual",
           "articleType": "Casual Shoes", "season": "Summer"}
    assert build_caption(row) == "tan men casual shoes for summer"
