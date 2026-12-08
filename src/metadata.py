"""Product metadata, aligned row-for-row with the embeddings.

Row i of embeddings/base.npy  <->  row i of load_metadata(ids)  (ids = base_ids.npy).
Used for: showing results (M6.1), labelling correct answers (M2.3, M3.2),
attribute filters (M5.2, M6.2).
"""
import numpy as np
import pandas as pd

from src import config

ATTR_COLS = ["gender", "masterCategory", "subCategory", "articleType",
             "baseColour", "season", "usage"]


def load_metadata(ids, clean_csv=config.CLEAN_CSV):
    """Metadata rows in exactly the order of `ids`. Missing text becomes 'Unknown'."""
    meta = pd.read_csv(clean_csv).set_index("id")
    absent = set(int(i) for i in ids) - set(meta.index)
    if absent:
        raise ValueError(f"{len(absent)} product ids have no metadata, e.g. {sorted(absent)[:3]}")
    meta = meta.loc[np.asarray(ids)].reset_index()
    meta["productDisplayName"] = meta["productDisplayName"].fillna("").astype(str)
    for col in ATTR_COLS:
        meta[col] = meta[col].fillna("Unknown").astype(str)
    return meta


def match_mask(meta, lowered=None, **attrs):
    """Boolean array: which products have ALL the given attributes (case-insensitive).

    match_mask(meta, gender="Women", baseColour=["Red", "Maroon"])
    A value of None is ignored, so a parsed query with no colour just skips that filter.

    lowered: optional dict used as a cache of lower-cased columns. Pass the same dict to many
    calls (as src/metrics.py does) so each column is lower-cased once, not once per query.
    """
    lowered = {} if lowered is None else lowered
    mask = np.ones(len(meta), dtype=bool)
    for col, wanted in attrs.items():
        if wanted is None:
            continue
        if col not in meta.columns:
            raise KeyError(f"unknown attribute '{col}'; choose from {ATTR_COLS}")
        wanted = [wanted] if isinstance(wanted, str) else list(wanted)
        if col not in lowered:
            lowered[col] = meta[col].str.lower().to_numpy()
        mask &= np.isin(lowered[col], [w.lower() for w in wanted])
    return mask
