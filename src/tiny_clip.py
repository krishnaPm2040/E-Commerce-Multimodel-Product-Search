"""A tiny stand-in for CLIP used by the torch tests (same attribute names as open_clip's CLIP).

Importing this file needs torch; the test files that use it call pytest.importorskip("torch") first.
"""
import math
import zlib

import numpy as np
import pandas as pd
import torch
from PIL import Image


class TinyClip(torch.nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.visual = torch.nn.Linear(3 * 4 * 4, dim)                       # image tower ('visual.*')
        self.token_embedding = torch.nn.Embedding(64, dim)                  # text tower
        self.text_projection = torch.nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(10.0)))

    def encode_image(self, x):
        return self.visual(x.flatten(1))

    def encode_text(self, tokens):
        return self.token_embedding(tokens).mean(dim=1) @ self.text_projection


def fake_preprocess(image):
    arr = np.asarray(image.resize((4, 4)), dtype=np.float32) / 255
    return torch.tensor(arr).permute(2, 0, 1)


def fake_tokenizer(texts):
    rows = [[zlib.crc32(w.encode()) % 64 for w in (t.split() + ["pad"] * 4)[:6]] for t in texts]
    return torch.tensor(rows, dtype=torch.long)


def make_world(tmp_path, n_train=16, n_val=16):
    """Flat-colour photos on disk, captions, and the metadata table of the validation products."""
    rng = np.random.default_rng(0)
    ids = np.arange(1, n_train + n_val + 1)
    for pid in ids:
        Image.new("RGB", (6, 6), tuple(int(c) for c in rng.integers(0, 255, 3))).save(tmp_path / f"{pid}.jpg")
    captions = [f"item number {pid}" for pid in ids]
    captions[1] = captions[0]                                               # two train products share a caption
    val_ids = ids[n_train:]
    val_meta = pd.DataFrame({
        "id": val_ids, "articleType": np.array(["Jeans", "Shirts"])[np.arange(len(val_ids)) % 2],
        "baseColour": "Blue", "gender": "Men", "usage": "Casual", "season": "Summer"})
    return (ids[:n_train], captions[:n_train]), (val_ids, captions[n_train:]), val_meta
