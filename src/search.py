"""Hybrid search: CLIP retrieval + attribute post-filtering.

Public contract used by the Day 6 Gradio app (M6.1/M6.2):

    search(text=..., image=..., filters=..., model=..., use_parsed_filters=...)

returns a :class:`SearchResult` with the ranked hits, the attributes parsed
from the query, any parsed filters that had to be relaxed to avoid zero
results, a one-line note for the UI, and encode/search timings.

Behaviour (reference-UI rules 2-5):

* Filter-row choices (``filters``) are strict and never relaxed.
* Parsed filters relax one at a time (season -> usage -> baseColour ->
  gender -> articleType) until at least one product matches, so they
  never return zero results.
* Results are filled to ``k`` with the best remaining products, flagged
  ``in_filters=False`` ("Outside filters").

The original ``HybridSearcher`` class is kept below for the Day 5
evaluation code and its tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.index import ProductIndex
from src.metadata import load_metadata, match_mask
from src.query_parse import parse_query

# Parsed attributes are dropped in this order when nothing matches.
RELAX_ORDER = ["season", "usage", "baseColour", "gender", "articleType"]

# Candidate pool fetched from FAISS before attribute filtering.
# Large enough to find filter matches without scanning the whole catalogue.
POOL_SIZE = 500


def _flat(ids, scores):
    ids = np.asarray(ids)
    scores = np.asarray(scores)
    if ids.ndim == 2:
        ids, scores = ids[0], scores[0]
    return [str(i) for i in ids], [float(s) for s in scores]


@dataclass
class Hit:
    id: int
    name: str
    gender: str
    article_type: str
    colour: str
    season: str
    usage: str
    score: float  # cosine similarity
    in_filters: bool = True  # False = filled in outside the filters


@dataclass
class SearchResult:
    items: list[Hit]  # best first, at most k
    parsed: dict[str, str]  # from src/query_parse.py, or the query photo's labels
    relaxed: list[str] = field(default_factory=list)  # parsed filters dropped
    note: str = ""  # one line shown above the gallery
    ms: dict[str, float] = field(default_factory=dict)  # {"encode": .., "search": ..}
    strict_empty: bool = False  # True when the filter row itself matched nothing


class _Engine:
    """One loaded model: its FAISS index plus aligned metadata."""

    def __init__(self, available: bool, index, metadata):
        self.available = available
        self.index = index
        self.metadata = metadata  # indexed like index.ids (row i == ids[i])
        self._lowered: dict = {}

    def mask(self, filters: dict):
        return match_mask(self.metadata, lowered=self._lowered, **filters)


_ENGINES: dict[str, _Engine] = {}


def register_engine(model: str, available: bool, index, metadata) -> None:
    """Called once at app start-up. ``model`` is "pretrained" or "finetuned"."""
    _ENGINES[model] = _Engine(available, index, metadata)


def _resolve(model: str) -> _Engine:
    engine = _ENGINES.get(model)
    if engine is None or not engine.available:
        # Silently fall back to the other model so the demo never crashes.
        other = "pretrained" if model == "finetuned" else "finetuned"
        engine = _ENGINES.get(other)
    if engine is None or (engine.index is None and engine.metadata is None):
        raise RuntimeError(
            "No search engine loaded. Register one with register_engine() "
            "at start-up (see app/app.py)."
        )
    return engine


def _retrieval(engine, *, text=None, image=None, pool: int, exclude_ids=None):
    """Run FAISS once and return flat (ids, {id: score}) for the top-``pool``."""
    started = time.perf_counter()
    if text is not None:
        ids, scores = engine.index.search_text(text, k=pool)
    else:
        ids, scores = engine.index.search_image(image, k=pool, exclude_ids=exclude_ids)
    encode_ms = (time.perf_counter() - started) * 1000.0
    # Encode+search are timed together here; split them if ProductIndex grows
    # separate encode/search methods.
    ids, scores = _flat(ids, scores)
    return ids, {str(i): s for i, s in zip(ids, scores)}, encode_ms


def _apply(engine, ids, filters):
    """Keep, in rank order, the ids whose true labels match every filter."""
    if not filters:
        return list(ids)
    allowed_idx = set(np.flatnonzero(engine.mask(filters)).tolist())
    allowed = {str(engine.metadata.iloc[i]["id"]) for i in allowed_idx}
    return [i for i in ids if str(i) in allowed]


def _to_hits(engine, ids, score_map, in_filters: list[bool]) -> list[Hit]:
    meta = engine.metadata
    by_id = {str(row["id"]): row for _, row in meta.iterrows()}
    hits = []
    for pid, ok in zip(ids, in_filters):
        row = by_id.get(str(pid))
        if row is None:
            continue
        hits.append(
            Hit(
                id=int(pid),
                name=str(row.get("productDisplayName", "")),
                gender=str(row.get("gender", "")),
                article_type=str(row.get("articleType", "")),
                colour=str(row.get("baseColour", "")),
                season=str(row.get("season", "")),
                usage=str(row.get("usage", "")),
                score=float(score_map.get(str(pid), 0.0)),
                in_filters=bool(ok),
            )
        )
    return hits


def search(
    text: str | None = None,
    image=None,
    *,
    filters: dict[str, str] | None = None,
    model: str = "pretrained",  # or "finetuned"
    use_parsed_filters: bool = False,  # True for "Fine-tuned + filters"
    exclude_id: int | None = None,  # query photo is a catalogue product
    k: int = 12,
) -> SearchResult:
    """Run one search and return a SearchResult (see module docstring)."""
    if text is None and image is None:
        raise ValueError("search() needs either text or an image.")

    engine = _resolve(model)
    filters = dict(filters or {})
    exclude_ids = [exclude_id] if exclude_id is not None else None

    # --- what the query "means" ---
    if text is not None:
        parsed_obj = parse_query(text)
        parsed = parsed_obj.filters()
    else:
        parsed = {}  # filled from the reference product below, if known

    # --- retrieval ---
    ids, score_map, encode_ms = _retrieval(
        engine, text=text, image=image, pool=POOL_SIZE, exclude_ids=exclude_ids
    )
    searched_at = time.perf_counter()

    # --- strict filter row (never relaxed) ---
    strict_ids = _apply(engine, ids, filters)
    if filters and not strict_ids:
        return SearchResult(
            items=[],
            parsed=parsed,
            note="No products match the filters you picked.",
            ms={"encode": encode_ms, "search": (time.perf_counter() - searched_at) * 1000.0},
            strict_empty=True,
        )

    # --- parsed filters (relaxed one at a time, never to zero) ---
    note_parts: list[str] = []
    relaxed: list[str] = []
    if text is None and exclude_id is not None:
        # Photo mode from a catalogue product: show its category + colour.
        ref = _to_hits(engine, [exclude_id], {}, [True])
        if ref:
            parsed = {"articleType": ref[0].article_type, "baseColour": ref[0].colour}

    final_ids, flags = strict_ids, [True] * len(strict_ids)
    if use_parsed_filters and parsed:
        # Parsed attributes already fixed by the filter row stay strict.
        active = {kk: vv for kk, vv in parsed.items() if kk not in filters}
        matched = _apply(engine, strict_ids, active)
        for key in RELAX_ORDER:
            if matched:
                break
            if key in active:
                del active[key]
                relaxed.append(key)
                matched = _apply(engine, strict_ids, active)
        if relaxed:
            labels = ", ".join(relaxed)
            note_parts.append(f"Nothing matched every attribute, so {labels} was dropped.")
        outside = [i for i in strict_ids if i not in set(matched)]
        final_ids = matched + outside
        flags = [True] * len(matched) + [False] * len(outside)
        if matched and len(matched) < k:
            note_parts.append(
                f"{len(matched)} product(s) match the filters; the rest are the "
                "closest products outside them."
            )

    # Fill to k: top of the (possibly filtered) ranking; if the pool itself
    # was smaller than k, top up from a bigger unfiltered retrieval.
    chosen = final_ids[:k]
    if len(chosen) < k and len(final_ids) < k:
        extra_ids, extra_scores, _ = _retrieval(
            engine,
            text=text,
            image=image,
            pool=max(POOL_SIZE * 4, k),
            exclude_ids=exclude_ids,
        )
        score_map.update({i: s for i, s in extra_scores.items() if i not in score_map})
        seen = set(chosen)
        for pid in _apply(engine, extra_ids, filters):
            if pid not in seen:
                chosen.append(pid)
                flags.append(False)
                seen.add(pid)
            if len(chosen) >= k:
                break

    hits = _to_hits(engine, chosen, score_map, flags[: len(chosen)])
    return SearchResult(
        items=hits,
        parsed=parsed,
        relaxed=relaxed,
        note=" ".join(note_parts),
        ms={
            "encode": encode_ms,
            "search": (time.perf_counter() - searched_at) * 1000.0,
        },
    )


# ---------------------------------------------------------------------------
# Legacy Day 5 API (evaluation scripts + tests). Unchanged behaviour.
# ---------------------------------------------------------------------------


class HybridSearcher:
    def __init__(self, index: ProductIndex, metadata=None) -> None:
        self.index = index
        if metadata is None:
            metadata = load_metadata(index.ids)
        self.metadata = metadata
        self._lowered: dict = {}

    def _apply_filters(self, ids, filters: dict):
        if not filters:
            return list(ids)
        mask = match_mask(self.metadata, lowered=self._lowered, **filters)
        allowed = set(self.metadata.loc[mask, "id"].astype(str).to_numpy())
        filtered = [i for i in ids if str(i) in allowed]
        if not filtered:
            return list(ids)
        return filtered

    def search_text(
        self,
        query: str,
        k: int = 10,
        filters: Optional[dict] = None,
    ):
        if filters is None:
            parsed = parse_query(query)
            filters = parsed.filters()

        ids, scores = self.index.search_text(query, k=max(k, 50) if filters else k)
        ids, scores = _flat(ids, scores)
        score_map = {str(i): s for i, s in zip(ids, scores)}
        filtered_ids = self._apply_filters(ids, filters)[:k]
        return filtered_ids, [score_map[i] for i in filtered_ids]

    def search_image(
        self,
        image,
        k: int = 10,
        filters: Optional[dict] = None,
        exclude_ids: Optional[list] = None,
    ):
        ids, scores = self.index.search_image(
            image, k=max(k, 50) if filters else k, exclude_ids=exclude_ids
        )
        ids, scores = _flat(ids, scores)
        score_map = {str(i): s for i, s in zip(ids, scores)}
        filtered_ids = self._apply_filters(ids, filters or {})[:k]
        return filtered_ids, [score_map[i] for i in filtered_ids]

    def search_text_batch(self, queries: list[str], k: int = 10):
        all_ids = []
        all_scores = []
        for q in queries:
            ids, scores = self.search_text(q, k=k)
            all_ids.append(ids)
            all_scores.append(scores)
        padded_ids = np.full((len(queries), k), "", dtype=object)
        padded_scores = np.zeros((len(queries), k), dtype=np.float32)
        for i, (ids, scores) in enumerate(zip(all_ids, all_scores)):
            n = min(k, len(ids))
            padded_ids[i, :n] = ids[:n]
            padded_scores[i, :n] = scores[:n]
        return padded_ids, padded_scores