"""Day 3 - the human query set (M3.1, M3.2) and the photo query set (M3.3), plus scoring (M3.4).

Human set  data/test_human.csv: one row per query. The rule columns say what a correct product
           must have. A cell can list several allowed values separated by '|' (for example
           gender 'Men|Unisex'); an empty cell means "no requirement".
Image set  data/test_image.csv: test-split products whose PHOTO is the query; a result is correct
           when it has the same article type and colour. The query product itself is never returned.

Both are scored with the SAME functions and metrics as everything else (src/metrics.py).
"""
import numpy as np
import pandas as pd
from PIL import Image

from src import config
from src.evaluate import search_in_batches
from src.metadata import load_metadata
from src.metrics import attribute_relevance, evaluate
from src.split import load_split

RULE_FIELDS = ["gender", "masterCategory", "subCategory", "articleType", "baseColour", "season", "usage"]


# ------------------------------------------------------------------ human set
def load_human_set(path=config.TEST_HUMAN_CSV):
    """Read the CSV as text (so empty cells stay empty strings)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def parse_rule(row):
    """One CSV row -> {'gender': ['Men', 'Unisex'], 'articleType': ['Jeans'], ...} (empty cells left out)."""
    rule = {}
    for field in RULE_FIELDS:
        value = str(row.get(field, "")).strip()
        if value:
            rule[field] = [v.strip() for v in value.split("|") if v.strip()]
    return rule


def human_rules(df):
    return [parse_rule(r) for r in df.to_dict("records")]


def count_relevant(rules, meta):
    """How many catalogue products satisfy each rule."""
    _, n_relevant = attribute_relevance(np.zeros((len(rules), 1), dtype=int), rules, meta)
    return n_relevant


def validate_human_set(df, meta, expected=None, min_relevant=5):
    """The 'every query has clear rules' check. Raises ValueError listing ALL problems found."""
    problems = []
    for col in ["id", "query"]:
        if col not in df.columns:
            raise ValueError(f"test_human.csv needs a '{col}' column")
    if expected is not None and len(df) != expected:
        problems.append(f"expected {expected} queries, found {len(df)}")
    if df["id"].duplicated().any():
        problems.append(f"duplicate ids: {sorted(df.loc[df['id'].duplicated(), 'id'])[:5]}")
    text = df["query"].str.strip().str.lower()
    if (text == "").any():
        problems.append("some queries are empty")
    if text.duplicated().any():
        problems.append(f"duplicate queries: {sorted(set(text[text.duplicated()]))[:5]}")

    vocab = {f: set(meta[f].str.lower()) for f in RULE_FIELDS}
    rules = human_rules(df)
    for qid, query, rule in zip(df["id"], df["query"], rules):
        if not rule:
            problems.append(f"{qid} '{query}': no rule at all (it would count every product as correct)")
        for field, values in rule.items():
            for v in values:
                if v.lower() not in vocab[field]:
                    problems.append(f"{qid} '{query}': {field} = '{v}' does not exist in the catalogue")
    if problems:
        raise ValueError("test_human.csv has problems:\n  - " + "\n  - ".join(problems))

    n_relevant = count_relevant(rules, meta)
    for qid, query, n in zip(df["id"], df["query"], n_relevant):
        if n < min_relevant:
            problems.append(f"{qid} '{query}': only {n} correct products in the catalogue "
                            f"(need at least {min_relevant})")
    if "n_relevant" in df.columns:
        stored = pd.to_numeric(df["n_relevant"], errors="coerce").to_numpy()
        stale = df["id"][stored != n_relevant]
        if len(stale):
            problems.append(f"n_relevant is out of date for {len(stale)} rows (e.g. {list(stale[:3])}); recompute it")
    if problems:
        raise ValueError("test_human.csv has problems:\n  - " + "\n  - ".join(problems))
    return {"n_queries": len(df), "n_relevant_min": int(n_relevant.min()),
            "n_relevant_median": int(np.median(n_relevant)), "n_relevant_max": int(n_relevant.max())}


def evaluate_human(pi, meta, df, k=config.TOP_K, batch_size=256):
    """Score a ProductIndex on the human set. Returns (scores, found, (hits, n_relevant))."""
    found = search_in_batches(pi, df["query"].tolist(), k, batch_size)
    hits, n_relevant = attribute_relevance(found, human_rules(df), meta)
    return {"attribute": evaluate(hits, n_relevant)}, found, (hits, n_relevant)


def evaluate_by_group(groups, hits, n_relevant):
    """Same metrics per group, e.g. per difficulty: {'easy': {...}, 'hard': {...}}."""
    groups = np.asarray(groups)
    return {g: evaluate(hits[groups == g], n_relevant[groups == g]) for g in sorted(set(groups))}


# ------------------------------------------------------------------ image set
def pick_image_queries(n=50, seed=config.SEED, min_group=10, split_json=config.SPLIT_JSON,
                       clean_csv=config.CLEAN_CSV):
    """Choose n TEST-split products as photo queries, spread over many article types.

    A product qualifies if its colour is known and at least `min_group` catalogue products share
    its article type + colour. The choice is seeded, so it is the same every time.
    """
    test_ids = np.asarray(load_split(split_json)["test"])
    all_ids = np.sort(pd.read_csv(clean_csv, usecols=["id"])["id"].to_numpy())
    meta = load_metadata(all_ids, clean_csv)
    size = meta.groupby(["articleType", "baseColour"])["id"].transform("size")
    meta = meta.assign(group_size=size)
    pool = meta[meta["id"].isin(test_ids) & (meta["baseColour"] != "Unknown") & (meta["group_size"] >= min_group)]

    rng = np.random.default_rng(seed)
    by_type = {t: g["id"].sort_values().to_numpy().copy() for t, g in pool.groupby("articleType")}
    types = sorted(by_type)
    rng.shuffle(types)
    for t in types:
        rng.shuffle(by_type[t])

    chosen, round_no = [], 0                       # one product per article type per round
    while len(chosen) < n and any(round_no < len(v) for v in by_type.values()):
        for t in types:
            if round_no < len(by_type[t]) and len(chosen) < n:
                chosen.append(int(by_type[t][round_no]))
        round_no += 1
    if len(chosen) < n:
        raise ValueError(f"only {len(chosen)} products qualify; lower min_group")

    out = meta.set_index("id").loc[chosen, ["articleType", "baseColour", "gender", "group_size"]].reset_index()
    out["n_relevant"] = out.pop("group_size") - 1   # the query product itself is never returned
    out.insert(0, "query_id", [f"i{i:03d}" for i in range(1, n + 1)])
    return out


def load_image_set(path=config.TEST_IMAGE_CSV):
    return pd.read_csv(path, dtype={"query_id": str, "articleType": str, "baseColour": str, "gender": str},
                       keep_default_na=False)


def validate_image_set(df, meta, expected=None, split_json=config.SPLIT_JSON):
    """Image-set checks: all queries from the test split, unique, labelled, and answerable."""
    problems = []
    if expected is not None and len(df) != expected:
        problems.append(f"expected {expected} image queries, found {len(df)}")
    if df["id"].duplicated().any():
        problems.append("the same product is used as a query twice")
    outside = set(df["id"].astype(int)) - set(load_split(split_json)["test"])
    if outside:
        problems.append(f"{len(outside)} query products are not in the test split, e.g. {sorted(outside)[:3]}")
    lab = meta.set_index("id")
    ids = df["id"].astype(int).to_numpy()
    for col in ("articleType", "baseColour"):
        wrong = df.loc[(lab.loc[ids, col].to_numpy() != df[col].to_numpy()), "id"]
        if len(wrong):
            problems.append(f"{col} label does not match the catalogue for {len(wrong)} rows")
    if (df["baseColour"].isin(["", "Unknown"])).any():
        problems.append("a query has no colour label")
    if (pd.to_numeric(df["n_relevant"]) < 1).any():
        problems.append("a query has no other correct product in the catalogue")
    if problems:
        raise ValueError("test_image.csv has problems:\n  - " + "\n  - ".join(problems))
    return {"n_queries": len(df), "n_relevant_min": int(pd.to_numeric(df["n_relevant"]).min())}


def evaluate_image(pi, meta, df, images_dir=config.IMAGES_DIR, k=config.TOP_K, batch_size=16):
    """Score photo queries. Correct = same article type and colour; the query product is excluded."""
    ids = df["id"].astype(int).to_numpy()
    found = []
    for s in range(0, len(ids), batch_size):
        batch_ids = ids[s:s + batch_size]
        images = []
        for pid in batch_ids:
            with Image.open(f"{images_dir}/{pid}.jpg") as im:
                images.append(im.convert("RGB"))
        found.append(pi.search_image(images, k, exclude_ids=batch_ids)[0])
    found = np.concatenate(found)

    rules = [{"articleType": a, "baseColour": c} for a, c in zip(df["articleType"], df["baseColour"])]
    hits, n_relevant = attribute_relevance(found, rules, meta)
    n_relevant = n_relevant - 1                      # attribute_relevance counted the query product too
    return {"attribute": evaluate(hits, n_relevant)}, found, (hits, n_relevant)
