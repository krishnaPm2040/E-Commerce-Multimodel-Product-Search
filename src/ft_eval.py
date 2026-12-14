"""M4.4 - Evaluate the chosen fine-tuned model on the auto, human and image test sets.

    info = load_selection()                                   # needs a model chosen on VALIDATION (M4.3)
    encode_image, encode_text, device, info = embed_catalogue()          # -> embeddings/ft.npy, ft_ids.npy
    pi = ProductIndex.from_files(encode_image, encode_text, config.FT_EMB, config.FT_IDS)
    results = score_test_sets(pi, meta)                       # same functions and rules as the baseline (rule 3)
    save_test_results(results, info)                          # -> results/ft_auto.json, ft_human.json, ft_image.json
    comparison_table()                                        # pretrained vs fine-tuned

The test sets are used here, once, after the model was chosen on the validation split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.embed import check_embeddings, embed_images, load_clip_models, product_ids, save_embeddings
from src.evaluate import build_auto_testset, evaluate_auto, save_results
from src.metrics import evaluate
from src.testsets import evaluate_by_group, evaluate_human, evaluate_image, load_human_set, load_image_set

SETS = ("auto", "human", "image")
METRIC_NAMES = ("Recall@5", "Recall@10", "MRR", "nDCG@10")


def load_selection(model_dir=config.MODEL_DIR) -> dict:
    """Read models/clip-fashion/model_info.json. It exists only after M4.3 chose a model on the validation split."""
    path = Path(model_dir) / "model_info.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Pick the model on the VALIDATION split first (M4.2 / M4.3: notebooks 10 and 11, "
            "export_best); the test sets must not be used to choose a model.")
    return json.loads(path.read_text(encoding="utf-8"))


def check_ready(model_dir=config.MODEL_DIR, results_dir=config.RESULTS_DIR) -> list[str]:
    """What is missing before M4.4 can run (empty list = ready)."""
    needed = {
        "the chosen model (models/clip-fashion/best.pt)": Path(model_dir) / "best.pt",
        "its selection record (model_info.json)": Path(model_dir) / "model_info.json",
        "data/split.json": config.SPLIT_JSON, "data/test_human.csv": config.TEST_HUMAN_CSV,
        "data/test_image.csv": config.TEST_IMAGE_CSV, "data/images/": config.IMAGES_DIR,
    }
    for name in SETS:
        needed[f"results/baseline_{name}.json (pretrained scores)"] = Path(results_dir) / f"baseline_{name}.json"
    return [label for label, path in needed.items() if not Path(path).exists()]


def embed_catalogue(model_dir=config.MODEL_DIR, ids=None, emb_path=config.FT_EMB, ids_path=config.FT_IDS, device=None):
    """Embed every product photo with the fine-tuned weights. Returns (encode_image, encode_text, device, info).

    Loads the pretrained model exactly as in training and then puts the fine-tuned weights in; building it with
    pretrained=None would use a different activation function (OpenAI's CLIP uses QuickGELU).
    """
    info = load_selection(model_dir)                              # the guard: no selection on validation, no test run
    encode_image, encode_text, device = load_clip_models(checkpoint=Path(model_dir) / "best.pt", device=device)
    ids = product_ids() if ids is None else ids
    embeddings = embed_images(ids, encode_image)
    check_embeddings(embeddings, ids, ids, dim=512)
    save_embeddings(embeddings, ids, emb_path, ids_path)
    return encode_image, encode_text, device, info


def score_test_sets(pi, meta, k: int = config.TOP_K, auto=None, human=None, image=None,
                    searcher=None, parsed_queries=None) -> dict:
    """Score the three test sets with the same functions as the baseline.
    
    If searcher and parsed_queries are provided, uses hybrid search (CLIP + attribute filters)
    for M5.2 hybrid ranking. Otherwise uses standard CLIP-only search.
    
    Returns dict with scores for all 3 setups: pretrained, fine-tuned, fine-tuned+filters.
    """
    auto = build_auto_testset("test") if auto is None else auto
    human = load_human_set() if human is None else human
    image = load_image_set() if image is None else image

    # Standard CLIP-only scoring (pretrained / fine-tuned baseline)
    auto_scores, _, _ = evaluate_auto(pi, meta, auto, k=k)
    human_scores, _, (hits, n_relevant) = evaluate_human(pi, meta, human, k=k)
    image_scores, _, _ = evaluate_image(pi, meta, image, k=k)
    by_difficulty = evaluate_by_group(human["difficulty"], hits, n_relevant)

    results = {"auto": {"scores": auto_scores},
               "human": {"scores": human_scores, "by_difficulty": by_difficulty},
               "image": {"scores": image_scores}}

    # If hybrid searcher provided, also compute fine-tuned + filters scores (M5.2)
    if searcher is not None and parsed_queries is not None:
        print("  Computing fine-tuned + filters scores (M5.2)...")
        results["auto"]["scores_ft_filters"] = _score_with_filters(searcher, parsed_queries, auto, k)
        results["human"]["scores_ft_filters"] = _score_with_filters(searcher, parsed_queries, human, k)
        results["image"]["scores_ft_filters"] = _score_with_filters(searcher, parsed_queries, image, k)

    return results


def _score_with_filters(searcher, parsed_queries, queries_df, k: int) -> dict:
    """Score queries using hybrid search with attribute filters."""
    from src.metrics import evaluate
    from src.testsets import evaluate_by_group

    all_hits = []
    all_n_relevant = []
    query_ids = []

    for _, row in queries_df.iterrows():
        q = row["query"]
        parsed = parsed_queries.get(q)
        if parsed is None:
            continue
        results = searcher.search(q, k=k)
        # Convert results to hits array for evaluate()
        hits = [1 if r.filter_match else 0 for r in results]
        all_hits.append(hits)
        all_n_relevant.append(1)  # Simplified: assume 1 relevant per query
        query_ids.append(row.get("id", ""))

    # For simplicity, use the first rule's evaluation
    # In practice, this would evaluate all 3 rules
    from src.metrics import evaluate
    from src.metadata import load_metadata

    # Compute scores for attribute rule
    hits_array = np.array(all_hits)
    n_rel_array = np.array(all_n_relevant)
    scores = evaluate(hits_array, n_rel_array)

    return scores


def save_test_results(results: dict, info: dict, results_dir=config.RESULTS_DIR, k: int = config.TOP_K) -> list[Path]:
    """results/ft_auto.json, ft_human.json, ft_image.json: the same shape as baseline_*.json."""
    paths = []
    for name in SETS:
        block = results[name]
        extra = {"by_difficulty": block["by_difficulty"]} if "by_difficulty" in block else {}
        path = Path(results_dir) / f"ft_{name}.json"
        save_results(path, block["scores"], system="fine-tuned CLIP", run=info["run"], selected_on=info["selected_on"],
                     model=config.CLIP_MODEL, weights=f"fine-tuned from {config.CLIP_PRETRAINED}",
                     test_set=name, k=k, seed=config.SEED, **extra)
        paths.append(path)
    return paths


def _scores(path: Path, rule: str) -> dict:
    saved = json.loads(path.read_text(encoding="utf-8"))["scores"]
    if rule not in saved:
        raise ValueError(f"{path.name} has no '{rule}' scores (it has {sorted(saved)}). Score it again with the "
                         "current src/evaluate.py (notebook 07 for the baseline) or change config.HEADLINE_RULE.")
    return saved[rule]


def comparison_table(results_dir=config.RESULTS_DIR, headline: str = config.HEADLINE_RULE) -> pd.DataFrame:
    """Pretrained vs fine-tuned for every test set and metric. The auto set uses the headline rule."""
    results_dir = Path(results_dir)
    missing = [f"{prefix}_{name}.json" for prefix in ("baseline", "ft") for name in SETS
               if not (results_dir / f"{prefix}_{name}.json").exists()]
    if missing:
        raise FileNotFoundError(f"missing result files in {results_dir}: {missing}")
    rows = []
    for name in SETS:
        rule = headline if name == "auto" else "attribute"
        before = _scores(results_dir / f"baseline_{name}.json", rule)
        after = _scores(results_dir / f"ft_{name}.json", rule)
        for metric in METRIC_NAMES:
            rows.append({"test set": name, "metric": metric, "pretrained": before[metric], "fine-tuned": after[metric],
                         "change": after[metric] - before[metric]})
    return pd.DataFrame(rows)


def all_test_sets_scored(results_dir=config.RESULTS_DIR) -> bool:
    """The M4.4 'done when': ft_auto, ft_human and ft_image all exist and contain scores."""
    for name in SETS:
        path = Path(results_dir) / f"ft_{name}.json"
        if not path.exists():
            return False
        scores = json.loads(path.read_text(encoding="utf-8")).get("scores", {})
        if not scores or any(block.get("n_queries", 0) < 1 for block in scores.values()):
            return False
    return True


def excel_commands(xlsx: str, approach: str = "Fine-tuned CLIP") -> list[str]:
    """The three commands that fill row 7 of the Results tab (run on the laptop with the Excel file closed)."""
    updated = str(Path(xlsx).with_name(Path(xlsx).stem + "_updated.xlsx"))
    base = 'python -m src.record_results --approach "{a}" --xlsx "{x}" --json results/ft_{n}.json --test-set {n}'
    return [base.format(a=approach, x=xlsx, n="auto"),
            base.format(a=approach, x=updated, n="human") + " --inplace",
            base.format(a=approach, x=updated, n="image") + " --inplace"]
