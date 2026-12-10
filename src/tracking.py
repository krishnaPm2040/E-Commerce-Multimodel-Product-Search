"""M4.2 - Experiment tracking: loss and validation Recall@10 per epoch go to Weights & Biases or MLflow.

    tracker = make_tracker("wandb", run_name="lr1e-5", params={...})
    tracker.log({"train_loss": 1.2, "val_recall_at_10": 0.71}, step=1)
    tracker.finish()

kind: "wandb" (free account, online charts that stay), "mlflow" (no account; writes ./mlruns) or "none".
The run record in <run>/train_log.json is written in every case, so nothing depends on a tracker.
"""
from __future__ import annotations

import math
import os
import re

from src import config


def clean_name(name: str) -> str:
    """MLflow accepts only letters, digits and _ - . space /. So 'Recall@10' becomes 'Recall_at_10'."""
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", str(name).replace("@", "_at_"))


def numeric_only(metrics: dict) -> dict:
    """Keep real numbers only (no text, None, bool, NaN or infinity); names made safe for every tracker."""
    out = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        out[clean_name(key)] = float(value)
    return out


def flatten(params: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    flat = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


class Tracker:
    """Does nothing. The other trackers have the same two methods."""

    kind = "none"

    def log(self, metrics: dict, step: int) -> None:
        pass

    def finish(self) -> None:
        pass


class WandbTracker(Tracker):
    kind = "wandb"

    def __init__(self, run_name: str, params: dict, project: str = config.WANDB_PROJECT):
        import wandb
        self._wandb = wandb
        self.run = wandb.init(project=project, name=run_name, config=flatten(params))

    def log(self, metrics: dict, step: int) -> None:
        self.run.log(numeric_only(metrics), step=step)

    def finish(self) -> None:
        self.run.finish()


class MlflowTracker(Tracker):
    kind = "mlflow"

    def __init__(self, run_name: str, params: dict, project: str = config.WANDB_PROJECT, uri: str | None = None):
        import mlflow
        self._mlflow = mlflow
        uri = uri or (config.ROOT / "mlruns").as_uri()
        if uri.startswith("file:"):
            # MLflow 3.x refuses the plain local folder store unless it is allowed explicitly
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(project)
        self.run = mlflow.start_run(run_name=run_name)
        mlflow.log_params({clean_name(k): str(v)[:250] for k, v in flatten(params).items()})

    def log(self, metrics: dict, step: int) -> None:
        self._mlflow.log_metrics(numeric_only(metrics), step=step)

    def finish(self) -> None:
        self._mlflow.end_run()


def make_tracker(kind: str | None, run_name: str, params: dict, project: str = config.WANDB_PROJECT,
                 **kwargs) -> Tracker:
    kind = (kind or "none").lower()
    if kind == "none":
        return Tracker()
    if kind == "wandb":
        return WandbTracker(run_name, params, project)
    if kind == "mlflow":
        return MlflowTracker(run_name, params, project, **kwargs)
    raise ValueError(f"unknown tracker '{kind}': use 'wandb', 'mlflow' or 'none'")
