"""M4.2 tests: validation hook logging and resuming finished tracked runs. No torch needed."""
import json

from src.finetune import SELECT_METRIC, ValidationTracking, run_experiments


def make_record(recall, lr=1e-5, freeze="none"):
    history = [{"epoch": 1, "train_loss": 1.0, "val_loss": 0.9, SELECT_METRIC: recall}]
    return {"config": {"lr": lr, "freeze": freeze, "epochs": 1}, "history": history,
            "epoch0": {SELECT_METRIC: 0.5}, "best_epoch": 1, "best_value": recall}


class FakeRetriever:
    def __call__(self, model):
        return {"val_recall_at_10": 0.5 if model == "pretrained" else 0.8}


class RecordingTracker:
    def __init__(self):
        self.calls = []

    def log(self, metrics, step):
        self.calls.append((step, dict(metrics)))


def test_validation_hooks_log_epoch_zero_and_every_epoch():
    tracker = RecordingTracker()
    hooks = ValidationTracking(FakeRetriever(), tracker)
    assert hooks.on_train_start("pretrained") == {"val_recall_at_10": 0.5}
    extra = hooks.on_epoch_end(1, {"train_loss": 1.0, "val_loss": 0.9}, "tuned")
    assert extra == {"val_recall_at_10": 0.8}
    assert tracker.calls[0] == (0, {"epoch": 0, "val_recall_at_10": 0.5})
    assert tracker.calls[1] == (1, {"train_loss": 1.0, "val_loss": 0.9, "val_recall_at_10": 0.8})


def test_finished_runs_are_not_repeated(tmp_path):
    for name, recall in (("lr1e-5", 0.70), ("lr1e-6", 0.55)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "train_log.json").write_text(json.dumps(make_record(recall)), encoding="utf-8")
    loaded = run_experiments(settings={"lr1e-5": {}, "lr1e-6": {}}, out_root=tmp_path, skip_done=True)
    assert set(loaded) == {"lr1e-5", "lr1e-6"} and loaded["lr1e-5"]["best_value"] == 0.70
