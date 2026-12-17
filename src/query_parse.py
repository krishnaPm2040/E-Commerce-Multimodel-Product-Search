"""Parse free-text product queries into structured attribute filters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

GENDERS = ["men", "women", "boys", "girls", "unisex"]
COLOURS = [
    "black", "blue", "white", "red", "green", "yellow", "pink", "purple",
    "brown", "grey", "gray", "orange", "navy", "maroon", "beige", "olive",
    "cream", "gold", "silver", "turquoise", "lavender", "magenta", "mauve",
    "lime", "peach", "rust", "teal", "violet", "burgundy", "khaki", "tan",
    "copper", "coral", "fuchsia", "indigo", "ivory", "mustard", "pearl",
    "plum", "scarlet", "azure", "bronze", "charcoal", "emerald", "mint",
    "peacock", "rose", "sapphire", "umber", "vermilion", "wine",
]
SEASONS = ["summer", "winter", "spring", "fall", "autumn"]
USAGE = ["casual", "formal", "sports", "party", "travel", "work", "home"]

ARTICLE_TYPES = [
    "casual shoes", "sports shoes", "formal shoes", "tshirts", "shirts",
    "watches", "jeans", "dress", "jacket", "coat", "top", "handbag",
    "bag", "shoes", "watch", "shorts", "trousers", "saree", "kurta",
    "sandals", "heels", "flats", "boots", "sneakers", "sunglasses",
    "belt", "wallet", "scarf", "cap", "hat",
]


@dataclass
class ParsedQuery:
    text: str
    gender: Optional[str] = None
    base_colour: Optional[str] = None
    article_type: Optional[str] = None
    season: Optional[str] = None
    usage: Optional[str] = None

    def filters(self) -> dict:
        return {
            k: v for k, v in {
                "gender": self.gender,
                "articleType": self.article_type,
                "baseColour": self.base_colour,
                "season": self.season,
                "usage": self.usage,
            }.items() if v is not None
        }


def _contains_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) is not None


def parse_query(
    query: str,
    article_types: Optional[list[str]] = None,
) -> ParsedQuery:
    text = query.strip()
    low = text.lower()

    parsed = ParsedQuery(text=text)

    for g in GENDERS:
        if _contains_word(low, g):
            parsed.gender = g
            break

    for c in COLOURS:
        if _contains_word(low, c):
            parsed.base_colour = c
            break

    for s in SEASONS:
        if _contains_word(low, s):
            parsed.season = "fall" if s in ("fall", "autumn") else s
            break

    for u in USAGE:
        if _contains_word(low, u):
            parsed.usage = u
            break

    if article_types:
        best = None
        best_len = 0
        for at in article_types:
            at_low = at.lower()
            if _contains_word(low, at_low) and len(at_low) > best_len:
                best = at
                best_len = len(at_low)
        parsed.article_type = best

    return parsed


def evaluate_parser(csv_path: str) -> dict:
    import pandas as pd

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    total = len(df)
    if total == 0:
        return {"overall": 0.0, "gender_acc": 0.0, "articleType_acc": 0.0,
                "baseColour_acc": 0.0, "season_acc": 0.0, "usage_acc": 0.0}

    correct = {"gender": 0, "articleType": 0, "baseColour": 0, "season": 0, "usage": 0}
    total_attr = {"gender": 0, "articleType": 0, "baseColour": 0, "season": 0, "usage": 0}
    fully_correct = 0

    for _, row in df.iterrows():
        p = parse_query(row["query"])
        parsed = {
            "gender": p.gender,
            "articleType": p.article_type,
            "baseColour": p.base_colour,
            "season": p.season,
            "usage": p.usage,
        }
        all_match = True
        for field in correct:
            expected = str(row.get(field, "")).strip()
            if not expected:
                continue
            total_attr[field] += 1
            got = parsed[field]
            allowed = [v.strip().lower() for v in expected.split("|") if v.strip()]
            if got is not None and got.lower() in allowed:
                correct[field] += 1
            else:
                all_match = False
        if all_match:
            fully_correct += 1

    return {
        "overall": fully_correct / total,
        "gender_acc": correct["gender"] / max(total_attr["gender"], 1),
        "articleType_acc": correct["articleType"] / max(total_attr["articleType"], 1),
        "baseColour_acc": correct["baseColour"] / max(total_attr["baseColour"], 1),
        "season_acc": correct["season"] / max(total_attr["season"], 1),
        "usage_acc": correct["usage"] / max(total_attr["usage"], 1),
    }
