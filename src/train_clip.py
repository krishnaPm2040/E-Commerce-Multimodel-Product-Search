"""M4.1 - Fine-tune CLIP on (image, caption) pairs with a contrastive loss.

    python -m src.train_clip --epochs 3 --lr 1e-5 --batch-size 128          (Colab T4: use !python ...)

What happens
  1. Pairs: product photo + its caption, from the TRAIN split only (val split = validation only;
     the test split is never touched, see check_no_leak).
  2. Loss: symmetric InfoNCE. Every other caption in the batch is a negative for an image and the
     other way round. Products with an IDENTICAL caption are not counted as negatives of each
     other (the catalogue has only ~5,200 distinct captions for 44,441 products, so in a batch of
     128 two products can share one caption; treating them as negatives would punish the model for
     being right).
  3. Small learning rate (1e-6 to 1e-5), AdamW, linear warm-up + cosine decay, gradient clipping,
     mixed precision (fp16 autocast + GradScaler) on a GPU.
  4. After every epoch: validation loss, the best checkpoint is kept, and an optional hook
     (on_epoch_end) lets M4.2 add validation Recall@10 and experiment tracking.

torch / open_clip are imported inside the functions that need them, so the helpers that do not
need them (schedule, batching, leak check, ...) can be used and tested without torch.
"""
from __future__ import annotations

import json
import logging
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config
from src.split import load_split

log = logging.getLogger(__name__)

TEXT_PREFIXES = ("token_embedding", "positional_embedding", "transformer", "ln_final", "text_projection", "text.")
LOGIT_SCALE_MAX = math.log(100)          # CLIP's own cap on the temperature


# ======================================================================= settings
@dataclass
class TrainConfig:
    lr: float = config.TRAIN_LR
    weight_decay: float = config.TRAIN_WEIGHT_DECAY
    batch_size: int = config.TRAIN_BATCH
    epochs: int = config.TRAIN_EPOCHS
    warmup_frac: float = config.TRAIN_WARMUP_FRAC
    max_grad_norm: float = 1.0
    freeze: str = "none"                  # "none" | "text" | "image"  (M4.3 compares these)
    mixed_precision: bool = True          # only used on a CUDA GPU
    num_workers: int = 0 if os.name == "nt" else 2     # Windows: keep 0
    seed: int = config.SEED
    run_name: str = "clip-ft"
    max_steps: int | None = None          # stop early (smoke tests)
    select_metric: str = "val_loss"       # validation metric that chooses best.pt (M4.2)
    log_every: int = 50

    def validate(self) -> None:
        """Fail early on settings that would ruin the pretrained model or make no sense."""
        if not 1e-7 <= self.lr <= 1e-4:
            raise ValueError(f"lr={self.lr}: use 1e-6 to 1e-5 (above 1e-4 destroys the pretrained weights)")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 (the other items are the negatives)")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if not 0 <= self.warmup_frac < 1:
            raise ValueError("warmup_frac must be in [0, 1)")
        if self.freeze not in ("none", "text", "image"):
            raise ValueError("freeze must be 'none', 'text' or 'image'")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if not self.select_metric:
            raise ValueError("select_metric must not be empty")


# ===================================================== pure helpers (no torch needed)
def lr_at_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_frac: float = 0.0) -> float:
    """Linear warm-up to base_lr, then cosine decay down to base_lr * min_lr_frac."""
    if total_steps < 1:
        raise ValueError("total_steps must be at least 1")
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))

def higher_is_better(metric: str) -> bool:
    """Recall/accuracy/MRR go up; losses go down."""
    return "loss" not in metric.lower()

def caption_group_ids(captions) -> np.ndarray:
    """Same number for identical captions (used to stop identical captions acting as negatives)."""
    codes, _ = pd.factorize(pd.Series(list(captions)))
    return codes.astype(np.int64)


def epoch_batches(n: int, batch_size: int, seed: int, epoch: int, drop_last: bool = True) -> list[np.ndarray]:
    """Shuffled index batches for one epoch. Same (seed, epoch) -> same batches; every epoch differs."""
    order = np.random.default_rng([seed, epoch]).permutation(n)
    batches = [order[i:i + batch_size] for i in range(0, n, batch_size)]
    if drop_last and batches and len(batches[-1]) < batch_size:
        batches.pop()                     # contrastive loss wants full, equal-sized batches
    return batches


class EpochBatches:
    """Batch sampler for a DataLoader: reshuffles each epoch (call set_epoch) but stays reproducible."""

    def __init__(self, n: int, batch_size: int, seed: int, shuffle: bool = True, drop_last: bool = True):
        self.n, self.batch_size, self.seed = n, batch_size, seed
        self.shuffle, self.drop_last, self.epoch = shuffle, drop_last, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        if self.shuffle:
            batches = epoch_batches(self.n, self.batch_size, self.seed, self.epoch, self.drop_last)
        else:                              # fixed order (validation): comparable from epoch to epoch
            batches = [np.arange(i, min(i + self.batch_size, self.n)) for i in range(0, self.n, self.batch_size)]
            if self.drop_last and batches and len(batches[-1]) < self.batch_size:
                batches.pop()
        return iter([b.tolist() for b in batches])

    def __len__(self) -> int:
        full, rest = divmod(self.n, self.batch_size)
        return full + (1 if rest and not self.drop_last else 0)


def tower_of(param_name: str) -> str:
    """Which part of CLIP a parameter belongs to: 'image', 'text' or 'other' (logit_scale)."""
    if param_name.startswith("visual."):
        return "image"
    if param_name.startswith(TEXT_PREFIXES):
        return "text"
    return "other"


def skips_weight_decay(name: str, ndim: int) -> bool:
    """Biases, norm layers, embeddings of position/class and the temperature get no weight decay."""
    return (ndim < 2 or "bias" in name or "ln_" in name or "bn" in name or "logit_scale" in name
            or "positional_embedding" in name or "class_embedding" in name)


def check_no_leak(train_ids, val_ids, test_ids) -> None:
    """Training must never see validation or test products, and validation must not see test."""
    train, val, test = set(map(int, train_ids)), set(map(int, val_ids)), set(map(int, test_ids))
    for a, b, label in ((train, test, "train and test"), (val, test, "val and test"), (train, val, "train and val")):
        both = a & b
        if both:
            raise ValueError(f"{len(both)} products are in both {label}, e.g. {sorted(both)[:3]}")


def load_pairs(split_name: str, split_json=config.SPLIT_JSON, captions_csv=config.CAPTIONS_CSV):
    """(ids, captions) of one split, in the order of split.json."""
    ids = np.asarray(load_split(split_json)[split_name])
    captions = pd.read_csv(captions_csv).set_index("id")["caption"]
    missing = [i for i in ids if i not in captions.index]
    if missing:
        raise ValueError(f"{len(missing)} products of the {split_name} split have no caption, e.g. {missing[:3]}")
    return ids, captions.loc[ids].tolist()


def check_images_exist(ids, images_dir=config.IMAGES_DIR) -> None:
    """Fail before training starts, not halfway through an epoch."""
    missing = [int(i) for i in ids if not (Path(images_dir) / f"{int(i)}.jpg").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training images are missing in {images_dir}, e.g. {missing[:3]}")


class PairDataset:
    """(photo, caption) pairs. A plain class: DataLoader only needs __len__ and __getitem__."""

    def __init__(self, ids, captions, images_dir, preprocess):
        if len(ids) != len(captions):
            raise ValueError("need one caption per product id")
        self.ids, self.captions = np.asarray(ids), list(captions)
        self.groups = caption_group_ids(self.captions)
        self.images_dir, self.preprocess = Path(images_dir), preprocess

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        with Image.open(self.images_dir / f"{int(self.ids[i])}.jpg") as im:
            image = self.preprocess(im.convert("RGB"))
        return image, self.captions[i], int(self.groups[i])


class Collate:
    """Turns a list of (image, caption, group) into tensors. A class (not a closure) so that it can be
    pickled when DataLoader workers are used on Windows."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        import torch
        images = torch.stack([b[0] for b in batch])
        tokens = self.tokenizer([b[1] for b in batch])
        groups = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return images, tokens, groups


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# =================================================================== loss (needs torch)
def _masked_logits(image_features, text_features, logit_scale, group_ids=None):
    """(n, n) similarity matrix: row i = image i against every caption of the batch.

    Entries where another product has the SAME caption as product i are set to -inf, so they are
    neither positives nor negatives. The diagonal (the real pair) is always kept.
    """
    import torch
    import torch.nn.functional as F
    image_features = F.normalize(image_features.float(), dim=-1)
    text_features = F.normalize(text_features.float(), dim=-1)
    logits = logit_scale.float() * image_features @ text_features.T
    if group_ids is not None:
        n = logits.shape[0]
        same_caption = group_ids[:, None] == group_ids[None, :]
        same_caption = same_caption & ~torch.eye(n, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(same_caption, float("-inf"))
    return logits


def clip_loss(image_features, text_features, logit_scale, group_ids=None):
    """Symmetric InfoNCE: (image->caption loss + caption->image loss) / 2.

    Call it OUTSIDE torch.autocast so the similarities are computed in float32.
    logit_scale is the temperature as a multiplier, i.e. model.logit_scale.exp().
    """
    import torch
    import torch.nn.functional as F
    logits = _masked_logits(image_features, text_features, logit_scale, group_ids)
    targets = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2


def in_batch_accuracy(image_features, text_features, logit_scale, group_ids=None) -> float:
    """Share of images whose own caption is the best of the batch (a quick progress signal)."""
    import torch
    with torch.no_grad():
        logits = _masked_logits(image_features, text_features, logit_scale, group_ids)
        return (logits.argmax(dim=1) == torch.arange(logits.shape[0], device=logits.device)).float().mean().item()


# ================================================================ model (needs torch)
def load_model(model_name=config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device=None):
    """Pretrained CLIP in float32 (the master weights stay fp32; fp16 is used only inside autocast)."""
    import open_clip
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, precision="fp32", device=device)
    return model, preprocess, open_clip.get_tokenizer(model_name), device


def apply_freeze(model, freeze: str) -> int:
    """Stop one tower from learning ('text' or 'image'). Returns how many parameters were frozen."""
    if freeze == "none":
        return 0
    n_frozen = 0
    for name, param in model.named_parameters():
        if tower_of(name) == freeze:
            param.requires_grad = False
            n_frozen += param.numel()
    if n_frozen == 0:
        raise ValueError(f"no '{freeze}' parameters found: this model does not use the usual CLIP names")
    return n_frozen


def make_optimizer(model, cfg: TrainConfig):
    import torch
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if skips_weight_decay(name, param.ndim) else decay).append(param)
    groups = [g for g in ({"params": decay, "weight_decay": cfg.weight_decay},
                          {"params": no_decay, "weight_decay": 0.0}) if g["params"]]
    if not groups:
        raise ValueError("nothing to train: every parameter is frozen")
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), eps=1e-6)


def _autocast(device, enabled: bool):
    import contextlib

    import torch
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.float16)


def _make_scaler(enabled: bool):
    import torch
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):            # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def evaluate_loss(model, loader, device, use_amp: bool) -> dict:
    """Mean contrastive loss and in-batch accuracy on a loader (fixed batches, no gradient)."""
    import torch
    model.eval()
    losses, accs = [], []
    with torch.no_grad():
        for images, tokens, groups in loader:
            images, tokens, groups = images.to(device), tokens.to(device), groups.to(device)
            with _autocast(device, use_amp):
                img_f, txt_f = model.encode_image(images), model.encode_text(tokens)
            scale = model.logit_scale.exp()
            losses.append(clip_loss(img_f, txt_f, scale, groups).item())
            accs.append(in_batch_accuracy(img_f, txt_f, scale, groups))
    return {"val_loss": float(np.mean(losses)), "val_acc": float(np.mean(accs))}


# =================================================================== training loop
def train(cfg: TrainConfig | None = None, *, bundle=None, train_data=None, val_data=None,
          on_train_start=None, on_epoch_end=None, device=None, out_dir=None,
          images_dir=config.IMAGES_DIR) -> dict:
    """Fine-tune CLIP. Returns the run record (also written to <out_dir>/train_log.json).

    bundle:        (model, preprocess, tokenizer) to use instead of loading pretrained CLIP (tests)
    train_data / val_data: (ids, captions) to use instead of the split files (tests)
    on_train_start: function(model) called once before training; returns epoch-0 metrics (M4.2)
    on_epoch_end:  function(epoch, metrics: dict, model) called after every epoch (M4.2 hook)
    """
    import torch
    cfg = cfg or TrainConfig()
    cfg.validate()
    set_seed(cfg.seed)

    if (train_data is None) != (val_data is None):
        raise ValueError("give both train_data and val_data, or neither")
    if train_data is None:
        train_ids, train_caps = load_pairs("train")
        val_ids, val_caps = load_pairs("val")
        split = load_split(config.SPLIT_JSON)
        check_no_leak(train_ids, val_ids, split["test"])       # the test split must stay untouched
    else:
        (train_ids, train_caps), (val_ids, val_caps) = train_data, val_data
    check_images_exist(list(train_ids) + list(val_ids), images_dir)

    if bundle is None:
        model, preprocess, tokenizer, device = load_model(device=device)
    else:
        model, preprocess, tokenizer = bundle
        device = device or "cpu"
        model = model.to(device)
    on_gpu = torch.device(device).type == "cuda"
    use_amp = bool(cfg.mixed_precision and on_gpu)
    n_frozen = apply_freeze(model, cfg.freeze)

    collate = Collate(tokenizer)
    train_sampler = EpochBatches(len(train_ids), cfg.batch_size, cfg.seed, shuffle=True)
    val_sampler = EpochBatches(len(val_ids), cfg.batch_size, cfg.seed, shuffle=False)
    if len(train_sampler) == 0 or len(val_sampler) == 0:
        raise ValueError(f"batch_size={cfg.batch_size} is larger than the train ({len(train_ids)}) "
                         f"or validation ({len(val_ids)}) set")
    loader_args = dict(num_workers=cfg.num_workers, collate_fn=collate, pin_memory=on_gpu,
                       persistent_workers=cfg.num_workers > 0)
    train_loader = torch.utils.data.DataLoader(
        PairDataset(train_ids, train_caps, images_dir, preprocess), batch_sampler=train_sampler, **loader_args)
    val_loader = torch.utils.data.DataLoader(
        PairDataset(val_ids, val_caps, images_dir, preprocess), batch_sampler=val_sampler, **loader_args)

    optimizer = make_optimizer(model, cfg)
    scaler = _make_scaler(use_amp)
    steps_per_epoch = len(train_loader)
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.max_steps is not None:
        total_steps = min(cfg.max_steps, total_steps)
    warmup_steps = int(cfg.warmup_frac * total_steps)
    trainable = [p for p in model.parameters() if p.requires_grad]

    out_dir = Path(out_dir or config.RUNS_DIR / cfg.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    log.info("training on %s (mixed precision: %s) | %d train / %d val pairs | %d steps per epoch | frozen: %s",
             device, use_amp, len(train_ids), len(val_ids), steps_per_epoch, cfg.freeze)

    epoch0 = {}
    if on_train_start is not None:
        extra = on_train_start(model)
        if isinstance(extra, dict):
            epoch0 = dict(extra)

    history, step, best_val, started = [], 0, float("inf"), time.perf_counter()
    higher = higher_is_better(cfg.select_metric)
    best_value, best_epoch = None, None
    try:
        for epoch in range(cfg.epochs):
            model.train()
            train_sampler.set_epoch(epoch)
            epoch_start, epoch_losses, seen, lr = time.perf_counter(), [], 0, cfg.lr
            for images, tokens, groups in train_loader:
                if step >= total_steps:
                    break
                lr = lr_at_step(step, total_steps, warmup_steps, cfg.lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                images, tokens, groups = images.to(device), tokens.to(device), groups.to(device)

                with _autocast(device, use_amp):                       # fast fp16 forward ...
                    img_f, txt_f = model.encode_image(images), model.encode_text(tokens)
                loss = clip_loss(img_f, txt_f, model.logit_scale.exp(), groups)   # ... loss in float32

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                with torch.no_grad():
                    model.logit_scale.clamp_(0, LOGIT_SCALE_MAX)

                epoch_losses.append(loss.item())
                seen += len(images)
                step += 1
                if step % cfg.log_every == 0:
                    log.info("epoch %d step %d/%d loss %.4f lr %.2e", epoch + 1, step, total_steps, loss.item(), lr)

            metrics = {"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)), "lr_end": lr,
                       "seconds": round(time.perf_counter() - epoch_start, 1),
                       "pairs_per_second": round(seen / max(1e-9, time.perf_counter() - epoch_start), 1)}
            metrics.update(evaluate_loss(model, val_loader, device, use_amp))
            if on_epoch_end is not None:
                extra = on_epoch_end(epoch + 1, metrics, model)
                if isinstance(extra, dict):
                    metrics.update(extra)
            if cfg.select_metric not in metrics:
                raise ValueError(
                    f"{cfg.select_metric!r} was not produced by the validation hook; "
                    f"available metrics: {sorted(k for k in metrics if k != 'epoch')}"
                )
            value = float(metrics[cfg.select_metric])
            improved = best_value is None or (value > best_value if higher else value < best_value)
            history.append(metrics)
            log.info("epoch %d: train %.4f | val %.4f | val acc %.3f", epoch + 1, metrics["train_loss"],
                     metrics["val_loss"], metrics["val_acc"])

            if improved:
                best_value, best_epoch = value, epoch + 1
                save_checkpoint(model, cfg, out_dir / "best.pt", epoch + 1, metrics)
            best_val = min(best_val, metrics["val_loss"])
            if step >= total_steps:
                break
    except torch.cuda.OutOfMemoryError as err:
        raise RuntimeError(f"GPU out of memory with batch_size={cfg.batch_size}: "
                           f"use --batch-size {max(2, cfg.batch_size // 2)}") from err

    save_checkpoint(model, cfg, out_dir / "last.pt", len(history), history[-1] if history else {})
    record = {
        "config": asdict(cfg), "device": str(device), "mixed_precision": use_amp,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if on_gpu else None,
        "n_train": len(train_ids), "n_val": len(val_ids), "steps": step, "frozen_parameters": n_frozen,
        "selected_by": cfg.select_metric, "best_epoch": best_epoch, "best_value": best_value,
        "epoch0": epoch0, "best_val_loss": best_val,
        "seconds": round(time.perf_counter() - started, 1), "history": history,
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
    }
    (out_dir / "train_log.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def save_checkpoint(model, cfg: TrainConfig, path, epoch: int, metrics: dict) -> None:
    import torch
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch,
                "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))}}, path)


# ============================================================================ command line
def main(argv=None) -> None:
    import argparse
    p = argparse.ArgumentParser(description="Fine-tune CLIP on the train split of the fashion catalogue.")
    p.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    p.add_argument("--lr", type=float, default=config.TRAIN_LR)
    p.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH)
    p.add_argument("--weight-decay", type=float, default=config.TRAIN_WEIGHT_DECAY)
    p.add_argument("--freeze", choices=["none", "text", "image"], default="none")
    p.add_argument("--no-amp", action="store_true", help="turn mixed precision off")
    p.add_argument("--num-workers", type=int, default=TrainConfig().num_workers)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (quick test)")
    p.add_argument("--run-name", default="clip-ft")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = TrainConfig(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size, epochs=args.epochs,
                      freeze=args.freeze, mixed_precision=not args.no_amp, num_workers=args.num_workers,
                      max_steps=args.max_steps, run_name=args.run_name)
    record = train(cfg)
    print(f"done in {record['seconds']} s | best val loss {record['best_val_loss']:.4f} | "
          f"peak GPU memory {record['peak_gpu_gb']} GB | saved to {config.RUNS_DIR / cfg.run_name}")


if __name__ == "__main__":
    main()
