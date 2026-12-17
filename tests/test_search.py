import pandas as pd

from src.search import HybridSearcher


class _FakeIndex:
    """Minimal stand-in for ProductIndex so tests run without CLIP/FAISS."""

    def __init__(self, ids, scores):
        self.ids = ids
        self.scores = scores

    def search_text(self, query, k=10):
        return self.ids[:k], self.scores[:k]

    def search_image(self, image, k=10, exclude_ids=None):
        exclude = set(exclude_ids or [])
        ids = [i for i in self.ids if str(i) not in exclude]
        return ids[:k], self.scores[:k]


def test_search_text_filters():
    meta = pd.DataFrame({
        "id": ["p1", "p2", "p3"],
        "gender": ["men", "women", "men"],
        "baseColour": ["red", "blue", "red"],
    })
    index = _FakeIndex(["p1", "p2", "p3"], [0.9, 0.8, 0.7])
    searcher = HybridSearcher(index, meta)

    ids, scores = searcher.search_text("red shirt", filters={"gender": "men", "baseColour": "red"})
    assert ids == ["p1", "p3"]
    assert scores == [0.9, 0.7]


def test_search_image_exclude_ids():
    meta = pd.DataFrame({"id": ["p1", "p2", "p3"]})
    index = _FakeIndex(["p1", "p2", "p3"], [0.9, 0.8, 0.7])
    searcher = HybridSearcher(index, meta)

    ids, scores = searcher.search_image(None, exclude_ids=["p1"])
    assert ids == ["p2", "p3"]