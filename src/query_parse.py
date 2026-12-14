"""M5.1 - Attribute extraction from queries.

Rules or a small model to pull colour, gender, category, season from the query text.
Used by M5.2 hybrid ranking to filter/boost products matching parsed attributes.
"""
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import pandas as pd

from .metadata import ATTR_COLS


# Canonical attribute vocabularies (lowercased for matching)
# These come from the dataset's unique values in the metadata
COLOURS = [
    "black", "white", "blue", "navy blue", "turquoise blue", "red", "pink", "rose",
    "brown", "coffee brown", "mushroom brown", "tan", "grey", "grey melange", "charcoal",
    "yellow", "mustard", "olive", "maroon", "burgundy", "purple", "lavender", "mauve",
    "orange", "beige", "cream", "gold", "silver", "steel", "green", "khaki", "peach",
    "magenta", "copper", "bronze", "multi", "off white"
]

GENDERS = ["men", "women", "unisex", "boys", "girls"]

SEASONS = ["summer", "winter", "fall", "spring"]

USAGES = [
    "casual", "formal", "sports", "ethnic", "smart casual", "party", "home",
    "travel", "gym", "work", "office", "wedding", "beach", "swim", "rain"
]

# Article types - use a broad set, can be extended from metadata
ARTICLE_TYPES = [
    "tshirts", "shirts", "jeans", "casual shoes", "sports shoes", "running shoes",
    "watches", "handbags", "tops", "dresses", "sweatshirts", "jackets", "sweaters",
    "shorts", "trousers", "track pants", "leggings", "sandals", "flip flops",
    "formal shoes", "flats", "heels", "sneakers", "boots", "caps", "belts",
    "wallets", "backpacks", "socks", "scarves", "sunglasses", "jewellery",
    "perfume", "lipstick", "nail polish", "lip gloss", "earrings", "caps",
    "briefs", "bra", "kurta", "kurti", "saree", "kurta sets", "duffel bag",
    "laptop bag", "clutches", "wallets", "ties", "cufflinks", "gloves",
    "hats", "scarves", "sarees", "lehenga", "suit", "blazer", "coat"
]

MASTER_CATEGORIES = ["apparel", "accessories", "footwear", "personal care", "sportswear", "fashion accessories"]


@dataclass
class ParsedQuery:
    """Result of parsing a query into structured attributes."""
    query: str
    colour: Optional[str] = None
    gender: Optional[str] = None
    article_type: Optional[str] = None
    season: Optional[str] = None
    usage: Optional[str] = None
    master_category: Optional[str] = None
    sub_category: Optional[str] = None
    raw_attributes: Dict[str, Any] = field(default_factory=dict)

    def to_filter_kwargs(self) -> Dict[str, Any]:
        """Convert to kwargs for metadata.match_mask()."""
        out = {}
        if self.colour:
            out["baseColour"] = self.colour
        if self.gender:
            out["gender"] = self.gender
        if self.article_type:
            out["articleType"] = self.article_type
        if self.season:
            out["season"] = self.season
        if self.usage:
            out["usage"] = self.usage
        if self.master_category:
            out["masterCategory"] = self.master_category
        if self.sub_category:
            out["subCategory"] = self.sub_category
        return out

    def is_empty(self) -> bool:
        """True if no attributes were extracted."""
        return all(v is None for v in [
            self.colour, self.gender, self.article_type,
            self.season, self.usage, self.master_category, self.sub_category
        ])


# --- Internal matching helpers ---

def _longest_match(text: str, vocab: List[str]) -> Optional[str]:
    """Return the longest vocabulary item found in text, or None."""
    matches = [v for v in vocab if v in text]
    if not matches:
        return None
    return max(matches, key=len)


def _match_colour(text: str) -> Optional[str]:
    """Extract colour from text. Handles multi-word colours."""
    return _longest_match(text, COLOURS)


def _match_gender(text: str) -> Optional[str]:
    """Extract gender from text."""
    # Check for explicit gender words
    for g in GENDERS:
        if re.search(rf"\b{re.escape(g)}\b", text):
            return g
    # Check for possessive forms
    if re.search(r"\bmen's\b|\bmen\b", text):
        return "men"
    if re.search(r"\bwomen's\b|\bwomen\b|\bladies?\b", text):
        return "women"
    if re.search(r"\bboys?\b", text):
        return "boys"
    if re.search(r"\bgirls?\b", text):
        return "girls"
    if re.search(r"\bunisex\b", text):
        return "unisex"
    return None


def _match_season(text: str) -> Optional[str]:
    """Extract season from text."""
    # Check for "autumn" first (maps to "fall")
    if re.search(r"\bautumn\b", text):
        return "fall"
    for s in SEASONS:
        if re.search(rf"\b{re.escape(s)}\b", text):
            return s
    return None


def _match_usage(text: str) -> Optional[str]:
    """Extract usage/occasion from text."""
    for u in USAGES:
        if re.search(rf"\b{re.escape(u)}\b", text):
            return u
    return None


def _match_article_type(text: str) -> Optional[str]:
    """Extract article type from text. Longest match wins."""
    return _longest_match(text, ARTICLE_TYPES)


def _match_master_category(text: str) -> Optional[str]:
    """Extract master category from text."""
    for m in MASTER_CATEGORIES:
        if re.search(rf"\b{re.escape(m)}\b", text):
            return m
    return None


# --- Public API ---

def parse_query(query: str) -> ParsedQuery:
    """Parse a natural language query into structured attributes.

    This is the main M5.1 function. It uses keyword/regex matching against
    canonical vocabularies. For production, this could be replaced with a
    fine-tuned NER model or LLM-based extractor.

    Args:
        query: Natural language search query (e.g., "black running shoes for men")

    Returns:
        ParsedQuery with extracted attributes (None if not found).
    """
    q = query.lower().strip()
    q_clean = re.sub(r"[^\w\s]", " ", q)  # Remove punctuation for matching
    q_clean = re.sub(r"\s+", " ", q_clean).strip()

    parsed = ParsedQuery(query=query)

    # Extract each attribute type
    parsed.colour = _match_colour(q_clean)
    parsed.gender = _match_gender(q_clean)
    parsed.article_type = _match_article_type(q_clean)
    parsed.season = _match_season(q_clean)
    parsed.usage = _match_usage(q_clean)
    parsed.master_category = _match_master_category(q_clean)

    # Store raw matches for debugging
    parsed.raw_attributes = {
        "colour": parsed.colour,
        "gender": parsed.gender,
        "article_type": parsed.article_type,
        "season": parsed.season,
        "usage": parsed.usage,
        "master_category": parsed.master_category,
    }

    return parsed


def parse_queries(queries: List[str]) -> List[ParsedQuery]:
    """Parse multiple queries at once."""
    return [parse_query(q) for q in queries]


def evaluate_parser(test_csv: str = "data/test_human.csv") -> Dict[str, float]:
    """Evaluate parser accuracy against test_human.csv.

    Compares extracted attributes against the labelled columns.
    Returns dict with per-attribute accuracy and overall score.
    """
    df = pd.read_csv(test_csv)
    correct = {col: 0 for col in ["gender", "articleType", "baseColour", "season", "usage"]}
    total = {col: 0 for col in correct}
    total_queries = 0

    for _, row in df.iterrows():
        query = row["query"]
        parsed = parse_query(query)

        # Compare each attribute
        for attr_col, parsed_attr in [
            ("gender", "gender"),
            ("articleType", "article_type"),
            ("baseColour", "colour"),
            ("season", "season"),
            ("usage", "usage"),
        ]:
            true_val = str(row[attr_col]).lower() if pd.notna(row[attr_col]) else ""
            pred_val = getattr(parsed, parsed_attr) or ""

            if true_val:
                total[attr_col] += 1
                # True value can be pipe-separated alternatives
                true_options = [v.strip() for v in true_val.split("|")]
                if pred_val in true_options:
                    correct[attr_col] += 1

        total_queries += 1

    # Compute per-attribute accuracy
    accuracies = {}
    for attr in correct:
        accuracies[f"{attr}_acc"] = correct[attr] / total[attr] if total[attr] > 0 else 1.0

    # Overall: fraction of queries where ALL present attributes are correct
    # (Simplified: average of per-attribute accuracies)
    accuracies["overall"] = sum(accuracies.values()) / len(accuracies)

    return accuracies


# --- Main for quick testing ---
if __name__ == "__main__":
    # Quick smoke test
    test_queries = [
        "black running shoes for men",
        "red dress for women",
        "blue jeans",
        "winter jacket for men",
        "pink top for girls",
        "formal black shoes for office men",
    ]

    print("Query Parsing Results:")
    print("-" * 80)
    for q in test_queries:
        p = parse_query(q)
        print(f"Query: {q}")
        print(f"  -> colour={p.colour}, gender={p.gender}, article_type={p.article_type}, "
              f"season={p.season}, usage={p.usage}, master_category={p.master_category}")

    print("\n" + "=" * 80)
    print("Evaluating on test_human.csv...")
    try:
        results = evaluate_parser()
        for k, v in results.items():
            print(f"  {k}: {v:.2%}")
    except FileNotFoundError:
        print("  test_human.csv not found, skipping evaluation.")