"""Tests for src/finetune.py: summaries, choosing the best run, exporting it, notes. No torch needed."""
import json

import pytest

from src.finetune import (
    SELECT_METRIC,
    ValidationTracking,
    choose_best,
    export_best,
    format_notes,
    history_frame,
    plot_history,
    run_experiments,
    summarize_runs,
    write_notes,
)


def make_record(lr, freeze, recalls, val_losses, train_losses, zero_shot=0.50):
    history = [{"epoch": i + 1, "train_loss": t, "val_loss": v, "val_acc": 0.5, SELECT_METRIC: r}
               for i, (r, v, t) in enumerate(zip(recalls, val_losses, train_losses))]
    best = max(range(len(recalls)), key=lambda i: recalls[i])
    return {"config": {"lr": lr, "freeze": freeze, "epochs": len(recalls)}, "history": history,
            "epoch0": {SELECT_METRIC: zero_shot, "val_recall_at_5": 0.3}, "best_epoch": best + 1,
            "best_value": recalls[best], "versions": {"torch": "x"}}


@pytest.fixture
def records():
    return {
        "lr1e-5": make_record(1e-5, "none", [0.60, 0.70, 0.68], [1.0, 0.8, 0.9], [1.1, 0.7, 0.5]),     # overfits at the end
        "lr1e-6": make_record(1e-6, "none", [0.52, 0.55, 0.57], [1.2, 1.1, 1.0], [1.3, 1.2, 1.1]),
        "lr1e-5-freeze-text": make_record(1e-5, "text", [0.58, 0.64, 0.66], [1.0, 0.9, 0.85], [1.1, 0.9, 0.8]),
        "bad": make_record(1e-5, "none", [0.45, 0.46, 0.47], [1.5, 1.5, 1.5], [1.5, 1.5, 1.5]),
    }


def test_history_frame_has_the_pretrained_model_as_epoch_zero(records):
    frame = history_frame(records)
    assert len(frame) == 4 * (3 + 1)
    zero = frame[(frame["run"] == "lr1e-5") & (frame["epoch"] == 0)].iloc[0]
    assert zero[SELECT_METRIC] == 0.50


def test_summary_ranks_runs_by_best_validation_recall(records):
    summary = summarize_runs(records)
    assert list(summary["run"]) == ["lr1e-5", "lr1e-5-freeze-text", "lr1e-6", "bad"]
    top = summary.iloc[0]
    assert top["best_epoch"] == 2 and top["best_value"] == 0.70 and top["gain_vs_zero_shot"] == pytest.approx(0.20)
    assert bool(top["beats_zero_shot"]) is True
    assert bool(summary[summary["run"] == "bad"].iloc[0]["beats_zero_shot"]) is False


def test_overfitting_signal(records):
    flags = dict(zip(summarize_runs(records)["run"], summarize_runs(records)["overfit"]))
    assert flags["lr1e-5"] is True or flags["lr1e-5"] == True                          # noqa: E712  val loss rose, train loss fell
    assert not flags["lr1e-6"] and not flags["lr1e-5-freeze-text"]


def test_summary_needs_the_validation_metric_in_every_epoch(records):
    del records["lr1e-6"]["history"][1][SELECT_METRIC]
    with pytest.raises(ValueError, match="validation hook"):
        summarize_runs(records)


def test_best_run_is_chosen_by_validation_only(records):
    assert choose_best(summarize_runs(records)) == "lr1e-5"
    with pytest.raises(ValueError):
        choose_best(summarize_runs({}))


def test_export_copies_the_checkpoint_and_writes_model_info(records, tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "clip-fashion"
    (runs / "lr1e-5").mkdir(parents=True)
    (runs / "lr1e-5" / "best.pt").write_bytes(b"fake checkpoint")
    info = export_best("lr1e-5", records["lr1e-5"], runs_dir=runs, out_dir=out)
    assert (out / "best.pt").read_bytes() == b"fake checkpoint"
    saved = json.loads((out / "model_info.json").read_text(encoding="utf-8"))
    assert saved["run"] == "lr1e-5" and saved["best_epoch"] == 2 and saved == info
    assert "validation" in saved["selected_on"] and "not used" in saved["note"]
    assert saved["val_metrics_at_best_epoch"][SELECT_METRIC] == 0.70
    assert saved["zero_shot_val_metrics"][SELECT_METRIC] == 0.50
    with pytest.raises(FileNotFoundError):
        export_best("lr1e-6", records["lr1e-6"], runs_dir=runs, out_dir=out)


def test_notes_state_the_facts_and_leave_room_for_your_conclusion(records, tmp_path):
    summary = summarize_runs(records)
    text = format_notes(summary, "lr1e-5")
    assert "validation" in text and "Best run: `lr1e-5`" in text and "0.7000" in text
    assert "Did **not** beat the pretrained model on validation: `bad`" in text
    assert "Freezing the text encoder" in text and "Lower learning rate" in text
    assert "What I conclude (write this yourself)" in text
    path = write_notes(summary, "lr1e-5", path=tmp_path / "notes" / "finetune.md")
    assert path.read_text(encoding="utf-8") == text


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


def test_finished_runs_are_not_repeated(records, tmp_path):
    for name, record in records.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "train_log.json").write_text(json.dumps(record), encoding="utf-8")
    loaded = run_experiments(settings={"lr1e-5": {}, "lr1e-6": {}}, out_root=tmp_path, skip_done=True)
    assert set(loaded) == {"lr1e-5", "lr1e-6"} and loaded["lr1e-5"]["best_epoch"] == 2


def test_plot_has_a_validation_panel_and_a_loss_panel(records):
    import matplotlib
    matplotlib.use("Agg")
    fig = plot_history(records)
    assert len(fig.axes) == 2
