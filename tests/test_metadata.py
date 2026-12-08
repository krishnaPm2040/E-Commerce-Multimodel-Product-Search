"""Tests for src/metadata.py."""
import numpy as np
import pandas as pd
import pytest

from src.metadata import load_metadata, match_mask


@pytest.fixture
def csv(tmp_path):
    df = pd.DataFrame({
        "id": [30, 10, 20, 40],                       # deliberately not sorted
        "gender": ["Men", "Women", "Women", None],
        "masterCategory": ["Apparel"] * 4,
        "subCategory": ["Topwear"] * 4,
        "articleType": ["Tshirts", "Dresses", "Dresses", "Shoes"],
        "baseColour": ["Blue", "Red", "Maroon", None],
        "season": ["Summer"] * 4, "year": [2012] * 4, "usage": ["Casual"] * 4,
        "productDisplayName": ["a", "b", None, "d"]})
    p = tmp_path / "styles_clean.csv"
    df.to_csv(p, index=False)
    return p


def test_rows_follow_the_order_of_ids(csv):
    ids = np.array([10, 20, 30, 40])
    meta = load_metadata(ids, csv)
    assert list(meta["id"]) == [10, 20, 30, 40]
    assert meta.loc[0, "articleType"] == "Dresses"      # id 10
    assert meta.loc[2, "articleType"] == "Tshirts"      # id 30


def test_missing_values_are_filled(csv):
    meta = load_metadata(np.array([10, 20, 30, 40]), csv)
    assert meta.loc[3, "gender"] == "Unknown" and meta.loc[3, "baseColour"] == "Unknown"
    assert meta.loc[1, "productDisplayName"] == ""


def test_unknown_product_id_raises(csv):
    with pytest.raises(ValueError):
        load_metadata(np.array([10, 999]), csv)


def test_match_mask_filters_and_is_case_insensitive(csv):
    meta = load_metadata(np.array([10, 20, 30, 40]), csv)
    assert list(match_mask(meta, gender="women")) == [True, True, False, False]
    assert list(match_mask(meta, gender="Women", baseColour="red")) == [True, False, False, False]
    assert list(match_mask(meta, baseColour=["Red", "Maroon"])) == [True, True, False, False]


def test_none_is_ignored_and_bad_column_raises(csv):
    meta = load_metadata(np.array([10, 20, 30, 40]), csv)
    assert match_mask(meta, gender=None, baseColour=None).all()
    with pytest.raises(KeyError):
        match_mask(meta, colour="Red")
