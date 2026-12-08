"""M2.4 - Auto test set from captions, and scoring a search system on it.

Query  = the caption of a product from the TEST split ("black men casual watches for winter").
Two ways to decide what is correct (both reported; the first is the main score):
  attribute   a product is correct if it has the labels the caption names
              (colour, gender, usage, article type, season) - many products can be correct
  exact_item  only the query's own product is correct (strict: many products share a caption)

The same functions are used for every approach (pretrained, fine-tuned, + filters).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.metadata import load_metadata
from src.metrics import attribute_relevance, evaluate, exact_relevance
from src.split import load_split

# The labels a caption talks about (see src/captions.py).
RULE_COLS = ["baseColour", "gender", "usage", "articleType", "season"]
# The labels a PICTURE can actually show. season and usage ("for fall", "casual") are noisy and
# often invisible, so the full rule partly measures label noise. Report both rules.
CORE_COLS = ["baseColour", "gender", "articleType"]


def _known(value):
    """A label we can require, or None if it is missing (the caption leaves those out too)."""
    if value is None or pd.isna(value) or str(value).strip() in ("", "Unknown", "NA"):
        return None
    return str(value).strip()


def rule_from_labels(row, cols=RULE_COLS):
    """The attribute rule for one product's caption, e.g.
    {'baseColour': 'Black', 'gender': 'Men', 'usage': 'Casual', 'articleType': 'Watches', 'season': 'Winter'}
    Missing labels are not required. Usage is dropped when the article type already says it,
    exactly like src/captions.py does ('sports' + 'Sports Shoes' -> 'sports shoes')."""
    rule = {c: _known(row[c]) for c in cols}
    usage, article = rule.get("usage"), rule.get("articleType")
    if usage and article and set(usage.lower().split()) & set(article.lower().split()):
        rule["usage"] = None
    return rule


def build_auto_testset(split_name="test", split_json=config.SPLIT_JSON,
                       captions_csv=config.CAPTIONS_CSV, clean_csv=config.CLEAN_CSV):
    """One row per product of the chosen split: id, caption and the label columns."""
    ids = np.asarray(load_split(split_json)[split_name])
    meta = load_metadata(ids, clean_csv)                       # rows in the order of ids
    captions = pd.read_csv(captions_csv).set_index("id")["caption"]
    df = meta[["id"] + RULE_COLS].copy()
    df.insert(1, "caption", captions.loc[df["id"]].to_numpy())
    return df


def search_in_batches(pi, texts, k=config.TOP_K, batch_size=256):
    """Text search for many queries. Returns the (n, k) product ids, best first."""
    texts = list(texts)
    found = [pi.search_text(texts[s:s + batch_size], k)[0] for s in range(0, len(texts), batch_size)]
    return np.concatenate(found)


def evaluate_auto(pi, meta, testset, k=config.TOP_K, batch_size=256):
    """Score a ProductIndex on the auto test set.

    meta: metadata aligned with the whole catalogue (load_metadata(pi.ids))
    Returns (scores, found, hits) - scores has three blocks:
      'attribute'       all five caption labels (colour, gender, usage, article type, season)
      'attribute_core'  only colour, gender and article type (what a picture can show)
      'exact_item'      only the query's own product
    hits has the 0/1 matrices so the failures can be inspected later (M5.4).
    """
    found = search_in_batches(pi, testset["caption"], k, batch_size)
    records = testset.to_dict("records")
    hits_a, n_a = attribute_relevance(found, [rule_from_labels(r) for r in records], meta)
    hits_c, n_c = attribute_relevance(found, [rule_from_labels(r, CORE_COLS) for r in records], meta)
    hits_b, n_b = exact_relevance(found, testset["id"].to_numpy())
    hits = {"attribute": (hits_a, n_a), "attribute_core": (hits_c, n_c), "exact_item": (hits_b, n_b)}
    scores = {name: evaluate(h, n) for name, (h, n) in hits.items()}
    return scores, found, hits


def save_results(path, scores, **info):
    """Write scores plus the settings that produced them (so every number is traceable)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"scores": scores, **info}, f, indent=2)  