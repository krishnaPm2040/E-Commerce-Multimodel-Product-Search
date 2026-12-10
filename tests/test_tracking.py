"""Tests for src/tracking.py. The MLflow / W&B tests run only when those packages are installed."""
import math
import os

import pytest

from src.tracking import Tracker, clean_name, flatten, make_tracker, numeric_only


def test_names_are_made_safe_for_mlflow():
    assert clean_name("Recall@10") == "Recall_at_10"
    assert clean_name("val_recall_at_10") == "val_recall_at_10"
    assert clean_name("a b/c-d.e") == "a b/c-d.e"                       # allowed characters stay
    assert clean_name("a#b$c") == "a_b_c"


def test_only_real_numbers_are_logged():
    out = numeric_only({"Recall@10": 0.5, "epoch": 3, "name": "x", "nothing": None, "flag": True,
                        "nan": float("nan"), "inf": math.inf})
    assert out == {"Recall_at_10": 0.5, "epoch": 3.0}


def test_nested_settings_are_flattened():
    assert flatten({"lr": 1e-5, "a": {"b": 1, "c": {"d": 2}}}) == {"lr": 1e-5, "a.b": 1, "a.c.d": 2}


def test_none_tracker_accepts_every_call():
    tracker = make_tracker("none", "run", {"lr": 1})
    assert isinstance(tracker, Tracker) and tracker.kind == "none"
    tracker.log({"x": 1.0}, step=0)
    tracker.finish()
    assert make_tracker(None, "run", {}).kind == "none"


def test_unknown_tracker_is_rejected():
    with pytest.raises(ValueError, match="unknown tracker"):
        make_tracker("tensorboard", "run", {})


def test_mlflow_round_trip(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)       # newer MLflow refuses the file store without it
    uri = (tmp_path / "mlruns").as_uri()
    tracker = make_tracker("mlflow", "run-a", {"lr": 1e-5, "nested": {"x": 1}}, project="test-exp", uri=uri)
    assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "true"
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")             # monkeypatch removes it again after the test
    tracker.log({"val_recall_at_10": 0.5, "train_loss": 1.2, "note": "ignored"}, step=0)
    tracker.log({"val_recall_at_10": 0.7}, step=1)
    run_id = tracker.run.info.run_id
    tracker.finish()

    client = mlflow.MlflowClient(tracking_uri=uri)
    history = sorted(client.get_metric_history(run_id, "val_recall_at_10"), key=lambda m: m.step)
    assert [round(m.value, 2) for m in history] == [0.5, 0.7]
    run = client.get_run(run_id)
    assert run.data.params["nested.x"] == "1" and "lr" in run.data.params
    assert run.info.run_name == "run-a"


def test_wandb_offline_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    tracker = make_tracker("wandb", "run-b", {"lr": 1e-5, "nested": {"x": 1}}, project="test-exp")
    tracker.log({"val_recall_at_10": 0.5, "Recall@5": 0.4}, step=0)
    tracker.log({"val_recall_at_10": 0.7}, step=1)
    tracker.finish()
    assert list((tmp_path / "wandb").glob("offline-run-*")), "W&B wrote no offline run"
