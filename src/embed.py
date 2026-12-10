"""M2.1 - Embed every product image with CLIP and save L2-normalised vectors.

Output: embeddings/base.npy      (n_products, 512) float32, rows have length 1
        embeddings/base_ids.npy  (n_products,)     product id of each row

The model-specific part (load_clip) is kept apart from the logic (embed_images,
check_embeddings, ...) so the logic can be unit-tested without downloading CLIP.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config


def l2_normalize(x, eps=1e-12):
    """Scale every row to length 1, so dot product == cosine similarity."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def product_ids(captions_csv=config.CAPTIONS_CSV):
    """All product ids, sorted. This fixes the row order of base.npy."""
    ids = pd.read_csv(captions_csv, usecols=["id"])["id"].astype(int)
    if ids.duplicated().any():
        raise ValueError("duplicate product ids: need exactly one vector per product")
    return np.sort(ids.to_numpy())


def load_checkpoint(model, path, map_location="cpu"):
    """Load a training checkpoint (or a plain state_dict) into model. Returns its metrics."""
    import torch
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state, metrics = checkpoint["model"], checkpoint.get("metrics", {})
    else:
        state, metrics = checkpoint, {}
    model.load_state_dict(state)
    return metrics


def load_clip_models(model_name=config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device=None,
                     checkpoint=None):
    """Load pretrained CLIP once. Returns (encode_image, encode_text, device).

    checkpoint: optional fine-tuned best.pt to load after the pretrained weights (M4.4).

    encode_image(list of PIL RGB images) -> numpy (n, 512)
    encode_text(list of strings)         -> numpy (n, 512)
    Neither is normalised yet; the search code normalises.
    """
    import contextlib

    import open_clip  # imported here so the rest of the file works without torch
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    if checkpoint is not None:
        load_checkpoint(model, checkpoint, map_location=device)
    model = model.to(device).eval()

    def amp():  # half precision on GPU: faster, less memory
        return torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else contextlib.nullcontext()

    @torch.no_grad()
    def encode_image(images):
        batch = torch.stack([preprocess(im) for im in images]).to(device)
        with amp():
            feats = model.encode_image(batch)
        return feats.float().cpu().numpy()

    @torch.no_grad()
    def encode_text(texts):
        tokens = tokenizer(list(texts)).to(device)
        with amp():
            feats = model.encode_text(tokens)
        return feats.float().cpu().numpy()

    return encode_image, encode_text, device


def load_clip(model_name=config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device=None):
    """Image encoder only (used by M2.1). Returns (encode, device)."""
    encode_image, _, device = load_clip_models(model_name, pretrained, device)
    return encode_image, device


def embed_images(ids, encode, images_dir=config.IMAGES_DIR,
                 batch_size=config.EMBED_BATCH, show_progress=True):
    """Embed data/images/<id>.jpg for every id, in the given order. Returns normalised vectors."""
    starts = range(0, len(ids), batch_size)
    if show_progress:
        from tqdm import tqdm
        starts = tqdm(starts, desc="embedding", unit="batch")

    chunks = []
    for start in starts:
        images = []
        for pid in ids[start:start + batch_size]:
            path = Path(images_dir) / f"{int(pid)}.jpg"
            if not path.exists():
                raise FileNotFoundError(f"no image for product {pid}: {path}")
            with Image.open(path) as im:
                images.append(im.convert("RGB"))   # some jpgs are grayscale/CMYK
        chunks.append(encode(images))
    return l2_normalize(np.concatenate(chunks))


def check_embeddings(emb, ids, expected_ids, dim=None, tol=1e-3):
    """The 'done when' check: one valid, normalised vector per product, in the right order."""
    emb, ids, expected_ids = np.asarray(emb), np.asarray(ids), np.asarray(expected_ids)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {emb.shape}")
    if emb.shape[0] != len(expected_ids):
        raise ValueError(f"{emb.shape[0]} vectors for {len(expected_ids)} products")
    if len(ids) != emb.shape[0] or not np.array_equal(ids, expected_ids):
        raise ValueError("saved ids do not match the product ids (wrong order or missing)")
    if dim is not None and emb.shape[1] != dim:
        raise ValueError(f"expected {dim} dimensions, got {emb.shape[1]}")
    if not np.isfinite(emb).all():
        raise ValueError("embeddings contain NaN or infinity")
    norms = np.linalg.norm(emb, axis=1)
    if np.abs(norms - 1).max() > tol:
        raise ValueError(f"vectors are not normalised (norm range {norms.min():.4f}-{norms.max():.4f})")
    return True


def save_embeddings(emb, ids, emb_path=config.BASE_EMB, ids_path=config.BASE_IDS):
    Path(emb_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, np.asarray(emb, dtype=np.float32))
    np.save(ids_path, np.asarray(ids, dtype=np.int64))


def load_embeddings(emb_path=config.BASE_EMB, ids_path=config.BASE_IDS):
    """Returns (embeddings, ids): row i of embeddings belongs to product ids[i]."""
    return np.load(emb_path), np.load(ids_path)
