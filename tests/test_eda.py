"""Tests for src/eda.py (pure logic only)."""
import pandas as pd

from src.eda import count_table, rare_classes


def test_count_table_counts_and_missing():
    df = pd.DataFrame({"gender": ["Men", "Men", "Women", None]})
    t = count_table(df, "gender")
    assert t.loc["Men", "count"] == 2
    assert t.loc["(missing)", "count"] == 1
    assert t["percent"].sum() == 100


def test_rare_classes_below_threshold():
    df = pd.DataFrame({"articleType": ["A"] * 5 + ["B"] * 2 + ["C"]})
    rare = rare_classes(df, "articleType", min_count=3)
    assert list(rare.index) == ["C", "B"]      # rarest first, A (5) is not rare