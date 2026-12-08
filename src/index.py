"""M2.2 - FAISS inner-product index with text -> image and image -> image search.

Vectors are L2-normalised, so inner product == cosine similarity (1.0 = identical).
IndexFlatIP is an exact search; for 44k x 512 it takes a few milliseconds, and
building it takes well under a second, so no index file needs to be saved.

    from src.embed import load_clip_models
    from src.index import ProductIndex
    enc_img, enc_txt, _ = load_clip_models()
    pi = ProductIndex.from_files(enc_img, enc_txt)
    ids, scores = pi.search_text("red floral summer dress", k=10)   # shape (1, 10)
"""
import time

import faiss
import numpy as np
from PIL import Image

from src import config
from src.embed import l2_normalize, load_embeddings


def build_index(emb):
    """Exact inner-product index over normalised vectors."""
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


class ProductIndex:
    """Search the catalogue. Row i of the index <-> product ids[i]."""

    def __init__(self, emb, ids, encode_image=None, encode_text=None, tol=1e-3):
        emb, ids = np.asarray(emb, dtype=np.float32), np.asarray(ids)
        if emb.ndim != 2 or len(emb) != len(ids):
            raise ValueError(f"need one id per vector, got {emb.shape} vectors and {len(ids)} ids")
        if np.abs(np.linalg.norm(emb, axis=1) - 1).max() > tol:
            raise ValueError("vectors must be L2-normalised (inner product = cosine)")
        self.ids = ids
        self.index = build_index(emb)
        self._encode_image = encode_image
        self._encode_text = encode_text

    @classmethod
    def from_files(cls, encode_image=None, encode_text=None,
                   emb_path=config.BASE_EMB, ids_path=config.BASE_IDS):
        emb, ids = load_embeddings(emb_path, ids_path)
        return cls(emb, ids, encode_image, encode_text)

    def __len__(self):
        return self.index.ntotal

    # ---- core search -------------------------------------------------
    def search_vectors(self, queries, k=config.TOP_K, exclude_ids=None):
        """Top-k products for each query vector. Returns (product_ids, scores), both (n, k).

        exclude_ids: one product id per query to leave out. Use it when the query image
        is itself in the catalogue, otherwise the best match is always the query itself.
        """
        q = l2_normalize(np.atleast_2d(queries))
        if q.shape[1] != self.index.d:
            raise ValueError(f"query has {q.shape[1]} dims, index has {self.index.d}")
        n = len(q)
        if exclude_ids is not None:
            exclude_ids = np.asarray(exclude_ids)
            if len(exclude_ids) != n:
                raise ValueError("give exactly one exclude id per query")
        extra = 0 if exclude_ids is None else 1
        k = max(1, min(k, len(self) - extra))

        scores, rows = self.index.search(np.ascontiguousarray(q), k + extra)
        found = self.ids[rows]
        if exclude_ids is None:
            return found, scores

        out_ids = np.empty((n, k), dtype=self.ids.dtype)
        out_scores = np.empty((n, k), dtype=np.float32)
        for r in range(n):
            keep = found[r] != exclude_ids[r]          # drop the query product if present
            out_ids[r] = found[r][keep][:k]
            out_scores[r] = scores[r][keep][:k]
        return out_ids, out_scores

    # ---- text -> image and image -> image ---------------------------
    def search_text(self, texts, k=config.TOP_K):
        """Text query (str or list of str) -> top-k products."""
        if self._encode_text is None:
            raise RuntimeError("no text encoder: build with ProductIndex(..., encode_text=...)")
        texts = [texts] if isinstance(texts, str) else list(texts)
        return self.search_vectors(self._encode_text(texts), k)

    def search_image(self, images, k=config.TOP_K, exclude_ids=None):
        """Image query (PIL image or list of them) -> top-k products."""
        if self._encode_image is None:
            raise RuntimeError("no image encoder: build with ProductIndex(..., encode_image=...)")
        images = [images] if isinstance(images, Image.Image) else list(images)
        images = [im.convert("RGB") for im in images]
        return self.search_vectors(self._encode_image(images), k, exclude_ids)


def check_index(pi, n_check=200, tol=1e-3):
    """Sanity check: every product must find itself (score ~ 1.0) when used as the query."""
    n = min(n_check, len(pi))
    vecs = pi.index.reconstruct_n(0, n)
    ids, scores = pi.search_vectors(vecs, k=1)
    if scores.min() < 1 - tol:
        raise ValueError(f"a product does not match itself (lowest score {scores.min():.4f})")
    return True


def measure_latency(fn, repeats=50, warmup=3):
    """Time a zero-argument function. Returns median / 95th percentile / max in milliseconds."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return {"median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "max_ms": float(max(times))}
