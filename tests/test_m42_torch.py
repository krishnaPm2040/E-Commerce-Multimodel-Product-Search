"""M4.2 tests that need torch: validation hook, epoch 0, best epoch chosen by validation Recall@10.

Skipped automatically when torch is not installed. A tiny fake CLIP is trained on the CPU.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.finetune import SELECT_METRIC, ValidationTracking  # noqa: E402
from src.tiny_clip import TinyClip, fake_preprocess, fake_tokenizer, make_world  # noqa: E402
from src.train_clip import TrainConfig, train  # noqa: E402
from src.val_recall import ValRetriever  # noqa: E402


class RecordingTracker:
    def __init__(self):
        self.calls = []

    def log(self, metrics, step):
        self.calls.append((step, dict(metrics)))


def make_retriever(tmp_path, val_data, val_meta):
    val_ids, val_captions = val_data
    return ValRetriever(val_ids, val_captions, fake_preprocess, fake_tokenizer, images_dir=tmp_path,
                        meta=val_meta, batch_size=8)


def test_retriever_encodes_the_validation_split_and_restores_training_mode(tmp_path):
    _, val_data, val_meta = make_world(tmp_path)
    retriever = make_retriever(tmp_path, val_data, val_meta)
    model = TinyClip()
    model.train()
    images, texts = retriever.encode(model)
    assert images.shape == (16, 8) and texts.shape == (16, 8)
    assert np.allclose(np.linalg.norm(images, axis=1), 1, atol=1e-5)
    assert np.allclose(np.linalg.norm(texts, axis=1), 1, atol=1e-5)
    assert model.training is True                                         # the hook must not leave the model in eval mode
    scores = retriever(model)
    assert 0.0 <= scores[SELECT_METRIC] <= 1.0 and "val_exact_item_recall_at_10" in scores


def test_retriever_is_deterministic(tmp_path):
    _, val_data, val_meta = make_world(tmp_path)
    retriever = make_retriever(tmp_path, val_data, val_meta)
    model = TinyClip()
    assert retriever(model) == retriever(model)


def test_training_logs_epoch_zero_and_picks_the_best_epoch_by_validation_recall(tmp_path):
    train_data, val_data, val_meta = make_world(tmp_path)
    torch.manual_seed(0)
    model = TinyClip()
    retriever = make_retriever(tmp_path, val_data, val_meta)
    pretrained_score = retriever(model)[SELECT_METRIC]                    # what the untouched model gets

    tracker = RecordingTracker()
    hooks = ValidationTracking(retriever, tracker)
    cfg = TrainConfig(epochs=3, batch_size=4, lr=1e-5, mixed_precision=False, num_workers=0,
                      select_metric=SELECT_METRIC, run_name="t")
    record = train(cfg, bundle=(model, fake_preprocess, fake_tokenizer), train_data=train_data, val_data=val_data,
                   on_epoch_end=hooks.on_epoch_end, on_train_start=hooks.on_train_start,
                   out_dir=tmp_path / "run", images_dir=tmp_path, device="cpu")

    assert record["selected_by"] == SELECT_METRIC
    assert record["epoch0"][SELECT_METRIC] == pytest.approx(pretrained_score)      # epoch 0 = the model before training
    values = [h[SELECT_METRIC] for h in record["history"]]
    assert len(values) == 3 and record["best_value"] == max(values)
    assert record["best_epoch"] == values.index(max(values)) + 1                   # the first best epoch wins ties
    assert [step for step, _ in tracker.calls] == [0, 1, 2, 3]                       # epoch 0, then every epoch
    assert tracker.calls[0][1]["epoch"] == 0 and "train_loss" in tracker.calls[1][1]
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "last.pt").exists()
    assert torch.load(tmp_path / "run" / "best.pt", map_location="cpu")["epoch"] == record["best_epoch"]


def test_selecting_by_a_metric_nobody_produces_fails_with_a_clear_message(tmp_path):
    train_data, val_data, _ = make_world(tmp_path)
    cfg = TrainConfig(epochs=1, batch_size=4, mixed_precision=False, num_workers=0, select_metric=SELECT_METRIC)
    with pytest.raises(ValueError, match="was not produced"):
        train(cfg, bundle=(TinyClip(), fake_preprocess, fake_tokenizer), train_data=train_data, val_data=val_data,
              out_dir=tmp_path / "run", images_dir=tmp_path, device="cpu")
