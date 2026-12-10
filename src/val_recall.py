"""M4.2 - Validation retrieval: after every epoch, how good is text -> image search on the VALIDATION split?

Queries   the captions of the validation products
Gallery   the photos of the validation products only (4,444, not the whole catalogue)
Correct   the same three rules as everywhere else: attribute, attribute_core, exact_item

Using only the validation gallery keeps it fast (seconds per epoch). The numbers are NOT comparable with
the test-set scores (the test searches the whole 44,441-product catalogue); they exist to compare epochs
and settings with each other, and with the pretrained model scored the same way ("epoch 0").
The headline rule (config.HEADLINE_RULE) also fills val_recall_at_10, the metric that picks the best epoch.
"""
from __future__ import annotations

import numpy as np

from src import config
from src.evaluate import CORE_COLS, rule_from_labels
from src.metadata import load_metadata
from src.metrics import attribute_relevance, evaluate, exact_relevance
from src.train_clip import Collate, EpochBatches, PairDataset, _autocast

RULES = ("attribute", "attribute_core", "exact_item")
METRICS = ("Recall@5", "Recall@10", "MRR", "nDCG@10")


def slug(metric: str) -> str:
    """'Recall@10' -> 'recall_at_10' (safe for every tracker)."""
    return metric.lower().replace("@", "_at_")


def top_k(similarities: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the k largest values in every row, best first."""
    k = min(k, similarities.shape[1])
    part = np.argpartition(-similarities, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(similarities, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


class ValRetriever:
    """Callable that scores a model on the validation split. Use it as a training hook."""

    def __init__(self, val_ids, val_captions, preprocess=None, tokenizer=None, images_dir=config.IMAGES_DIR,
                 meta=None, headline: str = config.HEADLINE_RULE, k: int = 10, batch_size: int = 256,
                 num_workers: int = 0):
        if headline not in RULES:
            raise ValueError(f"headline rule must be one of {RULES}")
        self.val_ids = np.asarray(val_ids)
        self.captions = list(val_captions)
        if len(self.val_ids) != len(self.captions):
            raise ValueError("need one caption per validation product")
        self.meta = load_metadata(self.val_ids) if meta is None else meta
        if not np.array_equal(self.meta["id"].to_numpy(), self.val_ids):
            raise ValueError("meta must list the validation products in the same order as val_ids")
        records = self.meta.to_dict("records")
        self.rules = {"attribute": [rule_from_labels(r) for r in records],
                      "attribute_core": [rule_from_labels(r, CORE_COLS) for r in records]}
        self.headline, self.k, self.batch_size, self.num_workers = headline, k, batch_size, num_workers
        self.preprocess, self.tokenizer, self.images_dir = preprocess, tokenizer, images_dir
        self._image_loader = None

    # ------------------------------------------------------------- numpy only
    def score(self, image_vectors: np.ndarray, text_vectors: np.ndarray) -> dict:
        """Search and score. Both inputs are L2-normalised (n, d); row i of each belongs to val product i."""
        similarities = text_vectors @ image_vectors.T                  # query i against every validation photo
        found = self.val_ids[top_k(similarities, self.k)]
        blocks = {}
        for rule, rules in self.rules.items():
            hits, n_relevant = attribute_relevance(found, rules, self.meta)
            blocks[rule] = evaluate(hits, n_relevant)
        hits, n_relevant = exact_relevance(found, self.val_ids)
        blocks["exact_item"] = evaluate(hits, n_relevant)

        out = {f"val_{rule}_{slug(m)}": block[m] for rule, block in blocks.items() for m in METRICS}
        headline_block = blocks[self.headline]
        out.update({f"val_{slug(m)}": headline_block[m] for m in METRICS})   # headline rule -> val_recall_at_10 ...
        return out

    # ------------------------------------------------------------- needs torch
    def encode(self, model):
        """Photo and caption vectors of the validation split from the CURRENT weights of `model`."""
        import torch
        import torch.nn.functional as F

        device = next(model.parameters()).device
        use_amp = device.type == "cuda"
        was_training = model.training
        model.eval()
        if self._image_loader is None:
            self._image_loader = torch.utils.data.DataLoader(
                PairDataset(self.val_ids, self.captions, self.images_dir, self.preprocess),
                batch_sampler=EpochBatches(len(self.val_ids), self.batch_size, seed=0, shuffle=False, drop_last=False),
                num_workers=self.num_workers, collate_fn=Collate(self.tokenizer))
        with torch.no_grad():
            images = []
            for batch, _, _ in self._image_loader:
                with _autocast(device, use_amp):
                    features = model.encode_image(batch.to(device))
                images.append(F.normalize(features.float(), dim=-1).cpu())
            texts = []
            for start in range(0, len(self.captions), self.batch_size):
                tokens = self.tokenizer(self.captions[start:start + self.batch_size]).to(device)
                with _autocast(device, use_amp):
                    features = model.encode_text(tokens)
                texts.append(F.normalize(features.float(), dim=-1).cpu())
        model.train(was_training)
        return torch.cat(images).numpy(), torch.cat(texts).numpy()

    def __call__(self, model) -> dict:
        images, texts = self.encode(model)
        return self.score(images, texts)
