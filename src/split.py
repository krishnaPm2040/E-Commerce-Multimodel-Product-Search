"""M1.5 - Train/val/test split (80/10/10) by product, stratified by category.

One row = one product, so splitting rows = splitting by product.
Called from notebooks/04_split.ipynb; saves data/split.json.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

# Fixed names of the three parts (they are the keys in split.json, not a setting).
# Sizes, seed, category column and MIN_STRATUM all come from src/config.py.
SPLITS = ("train", "val", "test")


def make_strata(labels, min_count=config.MIN_STRATUM):
    """Stratification key: the category, with rare categories pooled into '__rare__'."""
    labels = pd.Series(list(labels))
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    strata = labels.where(~labels.isin(rare), "__rare__")
    if (strata == "__rare__").sum() < min_count:      # pool itself too small to split
        strata = strata.replace("__rare__", counts.index[0])
    return strata.to_numpy()


def make_split(df, strat_col=config.STRAT_COL, id_col="id",
               train_frac=config.TRAIN_FRAC, val_frac=config.VAL_FRAC,
               test_frac=config.TEST_FRAC, seed=config.SEED,
               min_count=config.MIN_STRATUM):
    """Return {'train': [ids], 'val': [ids], 'test': [ids]} (sorted lists of ints).

    Two stratified steps: train vs (val+test), then val vs test.
    Rows are sorted by id first, so the result does not depend on row order.
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-9:
        raise ValueError("train/val/test fractions must add up to 1")
    if df[id_col].duplicated().any():
        raise ValueError("duplicate product ids: one product could land in two splits")
    if df[strat_col].isna().any():
        raise ValueError(f"missing values in '{strat_col}'")

    df = df.sort_values(id_col).reset_index(drop=True)
    ids = df[id_col].to_numpy()
    strata = make_strata(df[strat_col], min_count)
    holdout = val_frac + test_frac

    train_ids, temp_ids, _, temp_strata = train_test_split(
        ids, strata, test_size=holdout, stratify=strata, random_state=seed)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=test_frac / holdout, stratify=temp_strata, random_state=seed)

    return {name: sorted(int(i) for i in part)
            for name, part in zip(SPLITS, (train_ids, val_ids, test_ids))}


def check_split(split, all_ids):
    """The 'done when' check. Raises ValueError if the split is not valid."""
    sets = {k: set(split[k]) for k in SPLITS}
    for k in SPLITS:
        if len(sets[k]) != len(split[k]):
            raise ValueError(f"'{k}' lists the same product twice")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        both = sets[a] & sets[b]
        if both:
            raise ValueError(f"{len(both)} products are in both {a} and {b}")
    union = sets["train"] | sets["val"] | sets["test"]
    all_ids = set(int(i) for i in all_ids)
    if union != all_ids:
        raise ValueError(f"split covers {len(union)} products, expected {len(all_ids)} "
                         f"({len(all_ids - union)} missing, {len(union - all_ids)} unknown)")
    return True


def category_table(df, split, strat_col=config.STRAT_COL, id_col="id"):
    """Products per category in each split (for the notebook / README)."""
    lab = df.set_index(id_col)[strat_col]
    table = pd.DataFrame({k: lab.loc[split[k]].value_counts() for k in SPLITS}).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def save_split(split, path, seed, strat_col):
    """Write data/split.json (seed and settings are stored with the ids)."""
    out = {"seed": seed, "stratified_by": strat_col,
           "sizes": {k: len(split[k]) for k in SPLITS}, **split}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f)


def load_split(path):
    """Read data/split.json -> {'train': [...], 'val': [...], 'test': [...]}."""
    with open(path) as f:
        data = json.load(f)
    return {k: data[k] for k in SPLITS}