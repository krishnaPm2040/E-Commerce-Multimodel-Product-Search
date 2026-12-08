"""Tests for src/train_clip.py.

Part 1 needs no torch and runs everywhere (also on GitHub Actions without torch).
Part 2 needs torch; it is skipped automatically when torch is not installed. It trains a tiny fake
CLIP on the CPU, so it needs neither the real model nor a GPU.
"""
import json
import math
import zlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.train_clip import (
    EpochBatches,
    TrainConfig,
    caption_group_ids,
    check_images_exist,
    check_no_leak,
    epoch_batches,
    load_pairs,
    lr_at_step,
    skips_weight_decay,
    tower_of,
)

try:
    import torch
    HAS_TORCH = True
except Exception:                                   # not installed (or a broken install)
    HAS_TORCH = False
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch is not installed")


def numpy_loss(img, txt, scale, groups=None):
    """Plain-numpy version of the symmetric contrastive loss, used as the reference."""
    img = img / np.linalg.norm(img, axis=1, keepdims=True)
    txt = txt / np.linalg.norm(txt, axis=1, keepdims=True)
    logits = scale * img @ txt.T
    if groups is not None:
        same = (groups[:, None] == groups[None, :]) & ~np.eye(len(groups), dtype=bool)
        logits = np.where(same, -np.inf, logits)

    def cross_entropy(x):
        x = x - x.max(axis=1, keepdims=True)
        log_p = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
        return -np.mean(np.diag(log_p))
    return (cross_entropy(logits) + cross_entropy(logits.T)) / 2


# ================================================================ part 1: no torch needed
def test_reference_loss_by_hand():
    # two perfectly matching, orthogonal pairs and scale 2: each row is softmax([2, 0]) -> loss = log(1 + e^-2)
    eye = np.eye(2)
    assert numpy_loss(eye, eye, 2.0) == pytest.approx(math.log(1 + math.exp(-2)))
    # the same two products sharing ONE caption: the only candidate is the true pair -> loss 0
    assert numpy_loss(eye, eye, 2.0, groups=np.array([0, 0])) == pytest.approx(0.0)


def test_lr_schedule_warms_up_peaks_and_decays():
    lrs = [lr_at_step(s, total_steps=100, warmup_steps=10, base_lr=1e-5) for s in range(100)]
    assert lrs[0] == pytest.approx(1e-6)                       # (0 + 1) / 10 of the peak
    assert lrs[9] == pytest.approx(1e-5) and max(lrs) == pytest.approx(1e-5)
    assert all(a <= b for a, b in zip(lrs[:10], lrs[1:10]))    # rising in warm-up
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))     # falling afterwards
    assert lrs[-1] < 1e-8 and lr_at_step(55, 100, 10, 1e-5) == pytest.approx(5e-6, rel=0.05)


def test_lr_schedule_without_warmup_and_with_bad_input():
    assert lr_at_step(0, 50, 0, 1e-5) == pytest.approx(1e-5)
    with pytest.raises(ValueError):
        lr_at_step(0, 0, 0, 1e-5)


def test_epoch_batches_are_reproducible_and_change_each_epoch():
    a, b = epoch_batches(100, 16, seed=1, epoch=0), epoch_batches(100, 16, seed=1, epoch=0)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    other = epoch_batches(100, 16, seed=1, epoch=1)
    assert not all(np.array_equal(x, y) for x, y in zip(a, other))


def test_epoch_batches_drop_the_short_last_batch_and_never_repeat_an_item():
    batches = epoch_batches(100, 16, seed=0, epoch=0)
    assert len(batches) == 6 and all(len(b) == 16 for b in batches)
    flat = np.concatenate(batches)
    assert len(set(flat)) == len(flat) == 96
    assert sum(len(b) for b in epoch_batches(100, 16, 0, 0, drop_last=False)) == 100


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("drop_last", [True, False])
def test_batch_sampler_length_matches_what_it_yields(shuffle, drop_last):
    sampler = EpochBatches(100, 16, seed=0, shuffle=shuffle, drop_last=drop_last)
    assert len(sampler) == len(list(sampler)) == (6 if drop_last else 7)


def test_validation_sampler_is_the_same_every_epoch_and_training_sampler_is_not():
    val = EpochBatches(40, 8, seed=0, shuffle=False)
    first = list(val); val.set_epoch(5)
    assert first == list(val) == [list(range(i, i + 8)) for i in range(0, 40, 8)]
    train = EpochBatches(40, 8, seed=0, shuffle=True)
    one = list(train); train.set_epoch(1)
    assert one != list(train)


def test_identical_captions_share_a_group_id():
    assert caption_group_ids(["a", "b", "a", "c", "b"]).tolist() == [0, 1, 0, 2, 1]


def test_towers_and_weight_decay_rules():
    assert tower_of("visual.transformer.resblocks.0.attn.in_proj_weight") == "image"
    assert tower_of("transformer.resblocks.0.attn.in_proj_weight") == "text"
    assert tower_of("token_embedding.weight") == "text" and tower_of("text_projection") == "text"
    assert tower_of("logit_scale") == "other"
    assert skips_weight_decay("visual.ln_pre.weight", 1) and skips_weight_decay("logit_scale", 0)
    assert skips_weight_decay("visual.positional_embedding", 2)
    assert not skips_weight_decay("transformer.resblocks.0.mlp.c_fc.weight", 2)


def test_config_accepts_the_recommended_settings_and_rejects_dangerous_ones():
    TrainConfig(lr=1e-6, batch_size=64).validate()
    TrainConfig(lr=1e-5, batch_size=128, freeze="text").validate()
    for bad in (dict(lr=1e-3), dict(lr=1e-9), dict(batch_size=1), dict(epochs=0), dict(warmup_frac=1.0),
                dict(freeze="everything"), dict(max_steps=0)):
        with pytest.raises(ValueError):
            TrainConfig(**bad).validate()


def test_leak_check_blocks_test_products_in_training():
    check_no_leak([1, 2], [3], [4, 5])                          # fine
    with pytest.raises(ValueError, match="train and test"):
        check_no_leak([1, 4], [3], [4, 5])
    with pytest.raises(ValueError, match="val and test"):
        check_no_leak([1], [5], [4, 5])
    with pytest.raises(ValueError, match="train and val"):
        check_no_leak([1, 3], [3], [4])


def test_load_pairs_follows_the_split_and_reports_missing_captions(tmp_path):
    (tmp_path / "split.json").write_text(json.dumps({"train": [3, 1], "val": [2], "test": [4]}))
    pd.DataFrame({"id": [1, 2, 3, 4], "caption": ["one", "two", "three", "four"]}).to_csv(tmp_path / "c.csv", index=False)
    ids, caps = load_pairs("train", tmp_path / "split.json", tmp_path / "c.csv")
    assert ids.tolist() == [3, 1] and caps == ["three", "one"]
    pd.DataFrame({"id": [1, 2], "caption": ["one", "two"]}).to_csv(tmp_path / "c2.csv", index=False)
    with pytest.raises(ValueError, match="no caption"):
        load_pairs("train", tmp_path / "split.json", tmp_path / "c2.csv")


def test_missing_training_images_are_found_before_training_starts(tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "1.jpg")
    check_images_exist([1], tmp_path)
    with pytest.raises(FileNotFoundError, match="2"):
        check_images_exist([1, 2], tmp_path)


# =================================================================== part 2: needs torch
if HAS_TORCH:
    class TinyClip(torch.nn.Module):
        """A very small stand-in with the same attribute names as open_clip's CLIP."""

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

    def make_world(tmp_path, n_train=16, n_val=8):
        """Flat-colour photos; each product has its own caption except a few that share one."""
        rng = np.random.default_rng(0)
        ids = np.arange(1, n_train + n_val + 1)
        for pid in ids:
            Image.new("RGB", (6, 6), tuple(int(c) for c in rng.integers(0, 255, 3))).save(tmp_path / f"{pid}.jpg")
        caps = [f"item number {pid}" for pid in ids]
        caps[1] = caps[0]                                                       # two train products share a caption
        return (ids[:n_train], caps[:n_train]), (ids[n_train:], caps[n_train:])


@needs_torch
def test_loss_matches_the_numpy_reference():
    from src.train_clip import clip_loss
    rng = np.random.default_rng(3)
    img, txt = rng.normal(size=(6, 5)), rng.normal(size=(6, 5))
    groups = np.array([0, 1, 1, 2, 3, 3])
    scale = torch.tensor(7.0)
    plain = clip_loss(torch.tensor(img), torch.tensor(txt), scale).item()
    masked = clip_loss(torch.tensor(img), torch.tensor(txt), scale, torch.tensor(groups)).item()
    assert plain == pytest.approx(numpy_loss(img, txt, 7.0), rel=1e-4)
    assert masked == pytest.approx(numpy_loss(img, txt, 7.0, groups), rel=1e-4)
    assert masked != pytest.approx(plain)                                       # the mask really changes the loss


@needs_torch
def test_two_products_with_the_same_caption_are_not_negatives_of_each_other():
    from src.train_clip import clip_loss
    eye = torch.eye(2)
    assert clip_loss(eye, eye, torch.tensor(2.0), torch.tensor([0, 0])).item() == pytest.approx(0.0, abs=1e-6)
    assert clip_loss(eye, eye, torch.tensor(2.0)).item() == pytest.approx(math.log(1 + math.exp(-2)), rel=1e-5)


@needs_torch
def test_loss_gives_gradients_and_in_batch_accuracy_is_one_for_a_perfect_match():
    from src.train_clip import clip_loss, in_batch_accuracy
    img = torch.randn(4, 6, requires_grad=True)
    txt = torch.randn(4, 6, requires_grad=True)
    clip_loss(img, txt, torch.tensor(10.0), torch.tensor([0, 1, 2, 3])).backward()
    assert img.grad is not None and torch.isfinite(img.grad).all() and img.grad.abs().sum() > 0
    eye = torch.eye(5)
    assert in_batch_accuracy(eye, eye, torch.tensor(10.0)) == 1.0


@needs_torch
def test_freezing_one_tower_leaves_the_other_trainable():
    from src.train_clip import apply_freeze, make_optimizer
    model = TinyClip()
    n = apply_freeze(model, "text")
    assert n == model.token_embedding.weight.numel() + model.text_projection.numel()
    assert not model.token_embedding.weight.requires_grad and model.visual.weight.requires_grad
    assert model.logit_scale.requires_grad
    opt = make_optimizer(model, TrainConfig())
    in_optimizer = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(model.token_embedding.weight) not in in_optimizer and id(model.visual.weight) in in_optimizer
    assert opt.param_groups[0]["weight_decay"] == 0.1 and opt.param_groups[-1]["weight_decay"] == 0.0


@needs_torch
def test_freeze_fails_loudly_on_a_model_with_unknown_parameter_names():
    from src.train_clip import apply_freeze
    with pytest.raises(ValueError, match="usual CLIP names"):
        apply_freeze(torch.nn.Linear(2, 2), "text")


@needs_torch
def test_training_runs_saves_checkpoints_and_respects_the_frozen_tower(tmp_path):
    from src.train_clip import train
    train_data, val_data = make_world(tmp_path)
    torch.manual_seed(0)
    model = TinyClip()
    text_before = model.token_embedding.weight.detach().clone()
    image_before = model.visual.weight.detach().clone()

    seen = []
    cfg = TrainConfig(epochs=2, batch_size=4, lr=1e-5, freeze="text", mixed_precision=False, num_workers=0,
                      log_every=1, run_name="smoke")
    record = train(cfg, bundle=(model, fake_preprocess, fake_tokenizer), train_data=train_data, val_data=val_data,
                   on_epoch_end=lambda epoch, metrics, m: seen.append(epoch) or {"extra": 1.5},
                   out_dir=tmp_path / "run", images_dir=tmp_path)

    assert record["steps"] == 8 and len(record["history"]) == 2 and seen == [1, 2]
    assert record["history"][0]["extra"] == 1.5                                  # the hook can add metrics
    assert all(math.isfinite(h["train_loss"]) and math.isfinite(h["val_loss"]) for h in record["history"])
    assert torch.equal(model.token_embedding.weight, text_before)               # frozen tower did not move
    assert not torch.equal(model.visual.weight, image_before)                    # the other tower learned
    for name in ("best.pt", "last.pt", "train_log.json"):
        assert (tmp_path / "run" / name).exists()
    checkpoint = torch.load(tmp_path / "run" / "best.pt", map_location="cpu")
    assert {"model", "config", "epoch", "metrics"} <= set(checkpoint)
    assert json.loads((tmp_path / "run" / "train_log.json").read_text(encoding="utf-8"))["steps"] == 8


@needs_torch
def test_learning_rate_follows_the_schedule_and_max_steps_stops_early(tmp_path):
    from src.train_clip import train
    train_data, val_data = make_world(tmp_path)
    cfg = TrainConfig(epochs=3, batch_size=4, lr=1e-5, mixed_precision=False, num_workers=0, max_steps=5,
                      warmup_frac=0.4)
    record = train(cfg, bundle=(TinyClip(), fake_preprocess, fake_tokenizer), train_data=train_data,
                   val_data=val_data, out_dir=tmp_path / "run", images_dir=tmp_path)
    assert record["steps"] == 5 and len(record["history"]) == 2                  # 4 steps + 1 step, then stop
    assert record["history"][-1]["lr_end"] == pytest.approx(lr_at_step(4, 5, 2, 1e-5))


@needs_torch
def test_batch_larger_than_the_data_fails_clearly(tmp_path):
    from src.train_clip import train
    train_data, val_data = make_world(tmp_path)
    with pytest.raises(ValueError, match="larger than"):
        train(TrainConfig(batch_size=64, mixed_precision=False, num_workers=0),
              bundle=(TinyClip(), fake_preprocess, fake_tokenizer), train_data=train_data, val_data=val_data,
              out_dir=tmp_path / "run", images_dir=tmp_path)


@needs_torch
def test_missing_photo_stops_training_before_the_first_step(tmp_path):
    from src.train_clip import train
    train_data, val_data = make_world(tmp_path)
    (tmp_path / "3.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        train(TrainConfig(batch_size=4, mixed_precision=False, num_workers=0),
              bundle=(TinyClip(), fake_preprocess, fake_tokenizer), train_data=train_data, val_data=val_data,
              out_dir=tmp_path / "run", images_dir=tmp_path)
