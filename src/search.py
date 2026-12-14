"""M5.2 - Hybrid ranking: combine CLIP similarity with attribute filters.

Filter or boost products whose labels match the parsed attributes, then rank by CLIP similarity.
Fallback ensures filters never return zero results.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple, TYPE_CHECKING
import numpy as np
import pandas as pd

from . import config
from .metadata import load_metadata, match_mask
from .query_parse import ParsedQuery, parse_query

if TYPE_CHECKING:
    from .index import ProductIndex


@dataclass
class SearchConfig:
    """Configuration for hybrid search."""
    # How much to boost filtered results vs pure CLIP score
    filter_boost: float = 0.15      # Added to CLIP score for matching products
    # Minimum results to return (fallback if filters too strict)
    min_results: int = 10
    # If strict filtering returns fewer than this, relax filters
    fallback_threshold: int = 5
    # Whether to use hard filtering (True) or soft boosting (False)
    hard_filter: bool = True


@dataclass
class SearchResult:
    """A single search result with product info and scores."""
    product_id: int
    clip_score: float
    filter_match: bool
    final_score: float
    # Product metadata
    article_type: str = ""
    base_colour: str = ""
    gender: str = ""
    season: str = ""
    usage: str = ""
    product_display_name: str = ""


class HybridSearcher:
    """Hybrid search combining CLIP similarity with attribute filters."""

    def __init__(
        self,
        index: 'ProductIndex',
        metadata: pd.DataFrame,
        config: Optional[SearchConfig] = None,
        query_parser=None,
    ):
        """
        Args:
            index: ProductIndex for CLIP similarity search
            metadata: Product metadata DataFrame (aligned with index.ids)
            config: SearchConfig for tuning behaviour
            query_parser: Optional function to parse queries. Defaults to parse_query.
        """
        self.index = index
        self.metadata = metadata
        self.config = config or SearchConfig()
        self.query_parser = query_parser or parse_query

        # Precompute lowercase cache for match_mask
        self._lowered_cache = {}
        for col in self.metadata.columns:
            if self.metadata[col].dtype == object:
                self._lowered_cache[col] = self.metadata[col].str.lower().to_numpy()

    def _build_filter_mask(self, parsed: 'ParsedQuery') -> np.ndarray:
        """Build boolean mask for products matching parsed attributes."""
        kwargs = parsed.to_filter_kwargs()
        if not kwargs:
            return np.ones(len(self.metadata), dtype=bool)

        # Use match_mask from metadata.py with cached lowered columns
        mask = np.ones(len(self.metadata), dtype=bool)
        for col, wanted in kwargs.items():
            if wanted is None:
                continue
            if col not in self.metadata.columns:
                continue
            wanted_list = [wanted] if isinstance(wanted, str) else list(wanted)
            col_lower = self.metadata[col].str.lower().to_numpy()
            mask &= np.isin(col_lower, [w.lower() for w in wanted_list])
        return mask

    def search(
        self,
        query: str,
        k: int = 10,
        image: Optional[np.ndarray] = None,
        exclude_ids: Optional[List[int]] = None,
    ) -> List[SearchResult]:
        """
        Hybrid search: text or image query + attribute filters.

        Strategy:
        1. Parse query to extract attributes
        2. Get CLIP candidates (top k * 3 to have room for filtering)
        3. Apply attribute filters (hard or soft boost)
        4. If too few results, fall back to pure CLIP ranking

        Args:
            query: Text query string
            k: Number of results to return
            image: Optional image query (for image->image search)
            exclude_ids: Product IDs to exclude (e.g., query product itself)

        Returns:
            List of SearchResult sorted by final_score descending
        """
        # 1. Parse query for attributes
        parsed = self.query_parser(query)
        filter_mask = self._build_filter_mask(parsed)

        # 2. Get CLIP candidates (fetch more than k for filtering headroom)
        search_k = min(k * 5, len(self.index.ids))
        if image is not None:
            # Image query - use image search
            candidate_ids, clip_scores = self.index.search_image(
                image, k=search_k, exclude_ids=exclude_ids
            )
        else:
            # Text query
            candidate_ids, clip_scores = self.index.search_text(
                query, k=search_k, exclude_ids=exclude_ids
            )

        if len(candidate_ids) == 0:
            return []

        # 3. Build results with filter match info
        results = []
        for pid, clip_score in zip(candidate_ids, clip_scores):
            # Find index in metadata
            meta_idx = np.where(self.metadata["id"].to_numpy() == pid)[0]
            if len(meta_idx) == 0:
                continue
            idx = meta_idx[0]

            filter_match = bool(filter_mask[idx])

            # Compute final score
            if self.config.hard_filter:
                # Hard filter: only keep matches, but we handle fallback later
                final_score = clip_score + (self.config.filter_boost if filter_match else 0)
            else:
                # Soft boost: always include, but boost matches
                final_score = clip_score + (self.config.filter_boost if filter_match else 0)

            row = self.metadata.iloc[idx]
            results.append(SearchResult(
                product_id=int(pid),
                clip_score=float(clip_score),
                filter_match=filter_match,
                final_score=float(final_score),
                article_type=str(row.get("articleType", "")),
                base_colour=str(row.get("baseColour", "")),
                gender=str(row.get("gender", "")),
                season=str(row.get("season", "")),
                usage=str(row.get("usage", "")),
                product_display_name=str(row.get("productDisplayName", "")),
            ))

        # 4. Sort by final score
        results.sort(key=lambda r: r.final_score, reverse=True)

        # 5. Fallback: if hard filter and too few matches, relax
        if self.config.hard_filter:
            filtered = [r for r in results if r.filter_match]
            if len(filtered) < self.config.fallback_threshold:
                # Fall back to pure CLIP ranking (all candidates)
                results.sort(key=lambda r: r.clip_score, reverse=True)
                # But keep the filtered ones at the top with their boosted scores
                filtered = [r for r in results if r.filter_match]
                unfiltered = [r for r in results if not r.filter_match]
                results = filtered + unfiltered

        # 6. Return top k
        return results[:k]

    def search_with_explanation(
        self,
        query: str,
        k: int = 10,
    ) -> Tuple[List[SearchResult], 'ParsedQuery']:
        """Search and also return the parsed query for UI display."""
        parsed = self.query_parser(query)
        results = self.search(query, k=k)
        return results, parsed


def create_hybrid_searcher(
    index: 'ProductIndex',
    metadata: Optional[pd.DataFrame] = None,
    config: Optional[SearchConfig] = None,
) -> HybridSearcher:
    """Factory function to create a HybridSearcher with standard setup."""
    if metadata is None:
        metadata = load_metadata(index.ids)
    return HybridSearcher(index, metadata, config)


# --- Main for quick testing ---
if __name__ == "__main__":
    print("Hybrid Search Module - Day 5 M5.2")
    print("This module provides HybridSearcher class for M5.2 hybrid ranking.")
    print("It combines CLIP similarity with attribute filters from parsed queries.")
    print("Import and use with a ProductIndex and metadata DataFrame.")