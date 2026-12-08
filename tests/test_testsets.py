"""Tests for src/testsets.py on a small made-up catalogue."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.embed import l2_normalize
from src.index import ProductIndex
from src.metadata import load_metadata
from src.testsets import (RULE_FIELDS, count_relevant, evaluate_by_group, evaluate_human, evaluate_image,
                          human_rules, load_human_set, parse_rule, pick_image_queries, validate_human_set,
                          validate_image_set)

TYPES = ["Jeans", "Shirts", "Watches", "Heels"]
COLOURS = ["Black", "Blue"]


@pytest.fixture
def world(tmp_path):
    """48 products: 4 article types x 2 colours x 6 each. Vectors cluster by article type."""
    rows, k = [], 0
    for t in TYPES:
        for c in COLOURS:
            for _ in range(6):
                rows.append({"id": 100 + k, "gender": "Men" if k % 2 == 0 else "Women", "masterCategory": "Apparel",
                             "subCategory": "Topwear", "articleType": t, "baseColour": c, "season": "Summer",
                             "year": 2012, "usage": "Casual", "productDisplayName": f"p{k}"})
                k += 1
    clean = pd.DataFrame(rows)
    clean.to_csv(tmp_path / "clean.csv", index=False)
    ids = clean["id"].to_numpy()
    test = [int(i) for k, i in enumerate(ids) if k % 3 == 0]                 # test products spread over every type/colour
    split = {"train": [int(i) for i in ids if int(i) not in test], "val": [], "test": test}
    (tmp_path / "split.json").write_text(json.dumps(split))
    centre = np.eye(4)[clean["articleType"].map({t: i for i, t in enumerate(TYPES)}).to_numpy()]
    emb = l2_normalize(centre * 5 + np.random.default_rng(0).normal(size=(48, 4)) * 0.3)
    return tmp_path, clean, ids, emb, load_metadata(ids, tmp_path / "clean.csv")


def human_df(rows):
    base = {f: "" for f in RULE_FIELDS}
    return pd.DataFrame([{"id": f"h{i:03d}", "query": q, "difficulty": "easy", **base, **rule}
                         for i, (q, rule) in enumerate(rows, 1)])


# ------------------------------------------------------------------ rules
def test_parse_rule_splits_lists_and_skips_empty_cells():
    rule = parse_rule({"gender": "Men|Unisex", "articleType": "Jeans", "baseColour": "", "season": ""})
    assert rule == {"gender": ["Men", "Unisex"], "articleType": ["Jeans"]}


def test_count_relevant_by_hand(world):
    _, _, _, _, meta = world
    # Jeans (12 products), of which Black = 6, and Black + Men = 3 (Men on even k)
    assert count_relevant([{"articleType": ["Jeans"]}], meta).tolist() == [12]
    assert count_relevant([{"articleType": ["Jeans"], "baseColour": ["Black"]}], meta).tolist() == [6]
    assert count_relevant([{"articleType": ["Jeans"], "baseColour": ["Black"], "gender": ["Men"]}], meta).tolist() == [3]


# ------------------------------------------------------------- validation
def test_good_human_set_passes(world):
    _, _, _, _, meta = world
    df = human_df([("black jeans", {"articleType": "Jeans", "baseColour": "Black"}),
                   ("blue watch", {"articleType": "Watches|Heels", "baseColour": "Blue"})])
    info = validate_human_set(df, meta, expected=2, min_relevant=5)
    assert info["n_queries"] == 2 and info["n_relevant_min"] == 6


def test_validation_reports_every_problem(world):
    _, _, _, _, meta = world
    df = human_df([("black jeans", {"articleType": "Jeans", "baseColour": "Black"}),
                   ("Black Jeans", {"articleType": "Jeans"}),                       # duplicate text
                   ("a hat", {"articleType": "Hats"}),                              # label not in catalogue
                   ("anything", {})])                                               # no rule
    with pytest.raises(ValueError) as err:
        validate_human_set(df, meta, expected=5)
    message = str(err.value)
    for expected_text in ("expected 5 queries", "duplicate queries", "'Hats' does not exist", "no rule at all"):
        assert expected_text in message


def test_validation_rejects_rules_with_too_few_correct_products(world):
    _, _, _, _, meta = world
    df = human_df([("black men jeans", {"articleType": "Jeans", "baseColour": "Black", "gender": "Men"})])   # 3 products
    with pytest.raises(ValueError, match="only 3 correct products"):
        validate_human_set(df, meta, min_relevant=5)


def test_validation_detects_stale_n_relevant(world):
    _, _, _, _, meta = world
    df = human_df([("black jeans", {"articleType": "Jeans", "baseColour": "Black"})])
    df["n_relevant"] = "99"
    with pytest.raises(ValueError, match="out of date"):
        validate_human_set(df, meta)


def test_human_set_csv_round_trip_keeps_empty_cells(world, tmp_path):
    df = human_df([("black jeans", {"articleType": "Jeans", "baseColour": "Black"})])
    df.to_csv(tmp_path / "h.csv", index=False)
    back = load_human_set(tmp_path / "h.csv")
    assert human_rules(back) == [{"articleType": ["Jeans"], "baseColour": ["Black"]}]


# ------------------------------------------------------------ human scoring
def test_human_scoring_perfect_and_wrong_encoder(world):
    _, _, ids, emb, meta = world
    df = human_df([("jeans", {"articleType": "Jeans"}), ("watch", {"articleType": "Watches"})])
    df["difficulty"] = ["easy", "hard"]
    to_vec = {"jeans": emb[0], "watch": emb[24]}                           # a Jeans and a Watches product
    good = ProductIndex(emb, ids, encode_text=lambda t: np.stack([to_vec[x] for x in t]))
    scores, found, (hits, n_rel) = evaluate_human(good, meta, df, k=10)
    assert scores["attribute"]["Recall@5"] == 1.0 and scores["attribute"]["MRR"] == 1.0
    assert n_rel.tolist() == [12, 12]
    by = evaluate_by_group(df["difficulty"], hits, n_rel)
    assert set(by) == {"easy", "hard"} and by["easy"]["n_queries"] == 1

    swapped = {"jeans": emb[24], "watch": emb[0]}                          # each query points at the wrong type
    bad = ProductIndex(emb, ids, encode_text=lambda t: np.stack([swapped[x] for x in t]))
    assert evaluate_human(bad, meta, df, k=10)[0]["attribute"]["Recall@10"] == 0.0


# --------------------------------------------------------------- image set
def test_image_pick_is_seeded_spread_out_and_from_the_test_split(world):
    d, _, _, _, meta = world
    pick = lambda **kw: pick_image_queries(n=4, min_group=6, split_json=d / "split.json", clean_csv=d / "clean.csv", **kw)
    a = pick()
    assert a.equals(pick())                                                # same every time
    assert set(a["id"]) <= set(json.loads((d / "split.json").read_text())["test"])
    assert a["articleType"].nunique() == 4                                 # one per article type first
    assert (a["n_relevant"] == 5).all()                                    # 6 share type+colour, minus the query itself
    assert validate_image_set(a, meta, expected=4, split_json=d / "split.json")["n_queries"] == 4


def test_image_pick_fails_loudly_when_too_few_qualify(world):
    d, *_ = world
    with pytest.raises(ValueError, match="only"):
        pick_image_queries(n=40, min_group=6, split_json=d / "split.json", clean_csv=d / "clean.csv")


def test_image_validation_catches_wrong_labels_and_outsiders(world):
    d, _, _, _, meta = world
    good = pick_image_queries(n=4, min_group=6, split_json=d / "split.json", clean_csv=d / "clean.csv")
    wrong = good.copy(); wrong.loc[0, "baseColour"] = "Red"
    with pytest.raises(ValueError, match="baseColour label"):
        validate_image_set(wrong, meta, split_json=d / "split.json")
    outsider = good.copy(); outsider.loc[0, "id"] = 101                    # a train product (101 is not in the test split)
    with pytest.raises(ValueError, match="not in the test split"):
        validate_image_set(outsider, meta, split_json=d / "split.json")


def test_image_scoring_excludes_the_query_and_counts_same_type_and_colour(world, tmp_path):
    d, _, ids, emb, meta = world
    img_dir = tmp_path / "imgs"; img_dir.mkdir()
    for j, pid in enumerate(ids):                                          # flat image whose red value = row index * 4
        Image.new("RGB", (8, 8), (j * 4, 0, 0)).save(img_dir / f"{pid}.jpg", quality=100)
    fake_image_encoder = lambda ims: np.stack([emb[int(round(np.asarray(im)[0, 0, 0] / 4))] for im in ims])
    pi = ProductIndex(emb, ids, encode_image=fake_image_encoder)

    q = pick_image_queries(n=4, min_group=6, split_json=d / "split.json", clean_csv=d / "clean.csv")
    scores, found, (hits, n_rel) = evaluate_image(pi, meta, q, images_dir=img_dir, k=10, batch_size=3)
    assert found.shape == (4, 10)
    assert all(pid not in row for pid, row in zip(q["id"], found))         # the query is never returned
    assert (n_rel == 5).all() and hits.sum(axis=1).max() <= 5
    assert scores["attribute"]["Recall@5"] == 1.0                          # the cluster is the article type; same-colour ones rank among them
