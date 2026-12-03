"""Tests for src/split.py."""
import pandas as pd
import pytest

from src.split import check_split, load_split, make_split, make_strata, save_split


def toy(n_a=600, n_b=300, n_c=100, rare=3, single=1):
    cats = ["A"] * n_a + ["B"] * n_b + ["C"] * n_c + ["Rare"] * rare + ["Single"] * single
    return pd.DataFrame({"id": range(1000, 1000 + len(cats)), "articleType": cats})


def test_sizes_are_80_10_10():
    df = toy()
    s = make_split(df)
    n = len(df)
    assert abs(len(s["train"]) / n - 0.8) < 0.01
    assert abs(len(s["val"]) / n - 0.1) < 0.01
    assert abs(len(s["test"]) / n - 0.1) < 0.01


def test_no_product_in_two_splits_and_none_lost():
    df = toy()
    s = make_split(df)
    assert check_split(s, df["id"])
    assert len(set(s["train"]) | set(s["val"]) | set(s["test"])) == len(df)


def test_category_shares_are_kept():
    df = toy()
    s = make_split(df)
    lab = df.set_index("id")["articleType"]
    for part in ("train", "val", "test"):
        share_a = (lab.loc[s[part]] == "A").mean()
        assert abs(share_a - 600 / len(df)) < 0.01


def test_same_seed_same_split_and_different_seed_differs():
    df = toy()
    assert make_split(df, seed=1) == make_split(df, seed=1)
    assert make_split(df, seed=1) != make_split(df, seed=2)


def test_row_order_does_not_change_the_split():
    df = toy()
    shuffled = df.sample(frac=1, random_state=0)
    assert make_split(df) == make_split(shuffled)


def test_rare_categories_do_not_crash():
    df = toy(rare=2, single=1)           # pooled group has only 3 items
    assert check_split(make_split(df), df["id"])


def test_make_strata_pools_only_rare():
    s = make_strata(["A"] * 20 + ["B"] * 6 + ["C"] * 7 + ["D"] * 15)
    assert set(s) == {"A", "D", "__rare__"}


def test_make_strata_small_rare_pool_joins_biggest_category():
    s = make_strata(["A"] * 20 + ["B"] * 2 + ["C"] * 3 + ["D"] * 15)
    assert set(s) == {"A", "D"}


def test_check_split_catches_overlap_and_missing():
    ids = list(range(10))
    good = {"train": [0, 1, 2, 3, 4, 5, 6, 7], "val": [8], "test": [9]}
    assert check_split(good, ids)
    with pytest.raises(ValueError):
        check_split({"train": [0, 1, 2, 3, 4, 5, 6, 7], "val": [7, 8], "test": [9]}, ids)
    with pytest.raises(ValueError):
        check_split({"train": [0, 1, 2, 3, 4, 5, 6, 7], "val": [8], "test": []}, ids)


def test_bad_inputs_are_rejected():
    df = toy()
    with pytest.raises(ValueError):
        make_split(df, train_frac=0.7)                       # does not add up to 1
    with pytest.raises(ValueError):
        make_split(pd.concat([df, df.iloc[:1]]))             # duplicate id


def test_save_and_load_round_trip(tmp_path):
    df = toy()
    s = make_split(df)
    save_split(s, tmp_path / "split.json", seed=42, strat_col="articleType")
    assert load_split(tmp_path / "split.json") == s