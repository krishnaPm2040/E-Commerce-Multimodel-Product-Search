"""M4.2 + M4.3 - Tracked fine-tuning runs, comparison of settings on the VALIDATION split, keep the best.

    records = run_experiments(epochs=4, tracker="wandb")        # M4.2: train, log loss + validation Recall@10 per epoch
    summary = summarize_runs(records)                           # M4.3: one row per setting
    best = choose_best(summary)                                 # picked on VALIDATION only, never on test
    export_best(best, records[best])                            # -> models/clip-fashion/best.pt + model_info.json
    write_notes(summary, best)                                  # -> notes/finetune.md

Everything except run_experiments is plain pandas / file handling, so it works (and is tested) without torch.
"""
from __future__ import annotations

import gc
import json
import logging
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.tracking import make_tracker
from src.train_clip import TrainConfig, higher_is_better, load_model, load_pairs, train
from src.val_recall import ValRetriever

log = logging.getLogger(__name__)

SELECT_METRIC = "val_recall_at_10"     # validation Recall@10 under config.HEADLINE_RULE picks the best epoch and run

# M4.3 grid. The first run is the M4.2 run itself; the others answer "does it overfit? does freezing help?".
DEFAULT_SETTINGS = {
    "lr1e-5": {"lr": 1e-5},
    "lr1e-6": {"lr": 1e-6},
    "lr1e-5-freeze-text": {"lr": 1e-5, "freeze": "text"},
}


# ============================================================================ M4.2: tracked runs
class ValidationTracking:
    """Glue for train(): validation retrieval after every epoch + logging everything to the tracker."""

    def __init__(self, retriever, tracker):
        self.retriever, self.tracker = retriever, tracker

    def on_train_start(self, model) -> dict:
        """Epoch 0 = the pretrained model scored the same way (the line fine-tuning has to beat)."""
        extra = self.retriever(model)
        self.tracker.log({"epoch": 0, **extra}, step=0)
        return extra

    def on_epoch_end(self, epoch: int, metrics: dict, model) -> dict:
        extra = self.retriever(model)
        self.tracker.log({**metrics, **extra}, step=epoch)
        return extra


def run_experiments(settings: dict | None = None, epochs: int = 4, tracker: str = "wandb",
                    out_root=config.RUNS_DIR, skip_done: bool = True, base: dict | None = None,
                    device=None, images_dir=config.IMAGES_DIR) -> dict:
    """Train one model per setting and return {run name: run record}.

    settings: {name: TrainConfig overrides}, default DEFAULT_SETTINGS
    skip_done: a run whose train_log.json exists is not repeated (Colab can disconnect; run again to continue)
    Every run starts from a fresh pretrained model and uses the train split only; the best checkpoint is chosen
    by validation Recall@10 (SELECT_METRIC).
    """
    settings = DEFAULT_SETTINGS if settings is None else settings
    records = {}
    for name, overrides in settings.items():
        run_dir = Path(out_root) / name
        done = run_dir / "train_log.json"
        if skip_done and done.exists():
            log.info("run %s is already finished: loading %s", name, done)
            records[name] = json.loads(done.read_text(encoding="utf-8"))
            continue

        cfg = TrainConfig(**{**(base or {}), **overrides, "epochs": epochs, "run_name": name,
                             "select_metric": SELECT_METRIC})
        cfg.validate()                                         # fail before the model is loaded

        import torch
        model, preprocess, tokenizer, dev = load_model(device=device)
        val_ids, val_captions = load_pairs("val")
        retriever = ValRetriever(val_ids, val_captions, preprocess, tokenizer, images_dir=images_dir,
                                 num_workers=cfg.num_workers)
        tracker_run = make_tracker(tracker, name, asdict(cfg))
        hooks = ValidationTracking(retriever, tracker_run)
        try:
            records[name] = train(cfg, bundle=(model, preprocess, tokenizer), on_epoch_end=hooks.on_epoch_end,
                                  on_train_start=hooks.on_train_start, device=dev, out_dir=run_dir,
                                  images_dir=images_dir)
        finally:
            tracker_run.finish()
            del model, retriever, hooks                         # free the GPU before the next run
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return records


# ====================================================== M4.3: compare settings (validation only)
def history_frame(records: dict) -> pd.DataFrame:
    """Long table: one row per run and epoch (epoch 0 = the pretrained model), all numeric metrics."""
    rows = []
    for run, record in records.items():
        if record.get("epoch0"):
            rows.append({"run": run, "epoch": 0, **{k: v for k, v in record["epoch0"].items()
                                                    if isinstance(v, (int, float))}})
        for entry in record["history"]:
            rows.append({"run": run, **{k: v for k, v in entry.items() if isinstance(v, (int, float))}})
    return pd.DataFrame(rows)


def summarize_runs(records: dict, metric: str = SELECT_METRIC) -> pd.DataFrame:
    """One row per run, best first. 'best' means best on the VALIDATION metric."""
    if not records:
        raise ValueError("no runs to summarize")
    higher = higher_is_better(metric)
    rows = []
    for run, record in records.items():
        history = record["history"]
        values = [h.get(metric) for h in history]
        if not history or any(v is None for v in values):
            raise ValueError(f"run '{run}' has no '{metric}' in every epoch: was it trained with the validation hook?")
        best = int(np.argmax(values) if higher else np.argmin(values))
        zero_shot = (record.get("epoch0") or {}).get(metric)
        gain = None if zero_shot is None else values[best] - zero_shot
        low_loss = int(np.argmin([h["val_loss"] for h in history]))      # epoch where validation loss was lowest
        overfit = bool(history[-1]["val_loss"] > history[low_loss]["val_loss"] + 1e-9
                       and history[-1]["train_loss"] < history[low_loss]["train_loss"])
        rows.append({
            "run": run, "lr": record["config"]["lr"], "freeze": record["config"]["freeze"], "epochs": len(history),
            "zero_shot": zero_shot, "best_epoch": history[best]["epoch"], "best_value": values[best],
            "gain_vs_zero_shot": gain, "beats_zero_shot": None if gain is None else bool((gain > 0) == higher),
            "last_value": values[-1], "train_loss_last": history[-1]["train_loss"],
            "val_loss_last": history[-1]["val_loss"], "overfit": overfit,
        })
    frame = pd.DataFrame(rows)
    return frame.sort_values("best_value", ascending=not higher, kind="stable").reset_index(drop=True)


def choose_best(summary: pd.DataFrame) -> str:
    """Name of the run with the best validation score (the first row of summarize_runs). Test data is never used."""
    if summary.empty:
        raise ValueError("no runs to choose from")
    return str(summary.iloc[0]["run"])


def export_best(run_name: str, record: dict, runs_dir=config.RUNS_DIR, out_dir=config.MODEL_DIR,
                metric: str = SELECT_METRIC, headline: str = config.HEADLINE_RULE) -> dict:
    """Copy the chosen checkpoint to models/clip-fashion/ and write model_info.json next to it.

    model_info.json is also the proof that the model was chosen on validation: src/ft_eval.py (M4.4)
    refuses to evaluate on the test sets without it.
    """
    source = Path(runs_dir) / run_name / "best.pt"
    if not source.exists():
        raise FileNotFoundError(f"{source} not found: was run '{run_name}' trained here?")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, out_dir / "best.pt")

    best_epoch = record["best_epoch"]
    at_best = next(h for h in record["history"] if h["epoch"] == best_epoch)
    info = {
        "run": run_name,
        "selected_on": f"validation split ({metric}, hit rule '{headline}')",
        "note": "the test split was not used to choose this model",
        "best_epoch": best_epoch,
        "val_metrics_at_best_epoch": {k: v for k, v in at_best.items() if isinstance(v, (int, float))},
        "zero_shot_val_metrics": record.get("epoch0"),
        "config": record["config"],
        "versions": record.get("versions"),
        "checkpoint_mb": round((out_dir / "best.pt").stat().st_size / 2**20, 1),
    }
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _comparisons(summary: pd.DataFrame, metric: str) -> list[str]:
    """Plain sentences comparing runs that differ in one setting (freezing, learning rate)."""
    sentences = []
    rows = summary.to_dict("records")
    for a in rows:
        for b in rows:
            if a["run"] == b["run"]:
                continue
            if a["lr"] == b["lr"] and a["freeze"] == "text" and b["freeze"] == "none":
                diff = a["best_value"] - b["best_value"]
                sentences.append(f"Freezing the text encoder (`{a['run']}`) gave {a['best_value']:.4f} vs "
                                 f"{b['best_value']:.4f} for full fine-tuning (`{b['run']}`) at the same learning "
                                 f"rate: {diff:+.4f}.")
            if a["freeze"] == b["freeze"] and a["lr"] < b["lr"]:
                diff = a["best_value"] - b["best_value"]
                sentences.append(f"Lower learning rate {a['lr']:g} (`{a['run']}`) gave {a['best_value']:.4f} vs "
                                 f"{b['best_value']:.4f} at {b['lr']:g} (`{b['run']}`): {diff:+.4f}.")
    return sentences


def format_notes(summary: pd.DataFrame, best: str, metric: str = SELECT_METRIC,
                 headline: str = config.HEADLINE_RULE) -> str:
    """Markdown notes for M4.3: the table, facts worked out from the runs, and a place for your own conclusion."""
    top = summary[summary["run"] == best].iloc[0]
    lines = [
        "# Fine-tuning notes (M4.2 / M4.3)", "",
        f"Chosen on the **validation** split only (metric `{metric}`, hit rule `{headline}`). "
        "The test split was not used for any choice. Validation numbers search the validation photos only, so they are "
        "not comparable with test-set scores; they compare epochs and settings with each other.", "",
        "| run | learning rate | frozen | best epoch | pretrained (epoch 0) | best | gain | last epoch "
        "| overfitting signal |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.to_dict("records"):
        zero = "n/a" if r["zero_shot"] is None else f"{r['zero_shot']:.4f}"
        gain = "n/a" if r["gain_vs_zero_shot"] is None else f"{r['gain_vs_zero_shot']:+.4f}"
        lines.append(f"| {r['run']} | {r['lr']:g} | {r['freeze']} | {r['best_epoch']} | {zero} | {r['best_value']:.4f} "
                     f"| {gain} | {r['last_value']:.4f} | {'yes' if r['overfit'] else 'no'} |")
    lines += ["", "## Facts worked out from the runs", ""]
    gain = top["gain_vs_zero_shot"]
    gain_text = "" if gain is None else f" ({gain:+.4f} over the pretrained model)"
    lines.append(f"- Best run: `{best}` with {metric} {top['best_value']:.4f} at epoch "
                 f"{int(top['best_epoch'])}{gain_text}.")
    losers = [r["run"] for r in summary.to_dict("records") if r["beats_zero_shot"] is False]
    if losers:
        names = ", ".join(f"`{r}`" for r in losers)
        lines.append(f"- Did **not** beat the pretrained model on validation: {names}.")
    overfit = [r["run"] for r in summary.to_dict("records") if r["overfit"]]
    lines.append("- Overfitting signal (validation loss rose while training loss kept falling): "
                 + (", ".join(f"`{r}`" for r in overfit) if overfit else "none."))
    lines += [f"- {s}" for s in _comparisons(summary, metric)]
    lines += ["", "## What I conclude (write this yourself)", "", "- ", ""]
    return "\n".join(lines)


def write_notes(summary: pd.DataFrame, best: str, path=None, metric: str = SELECT_METRIC,
                headline: str = config.HEADLINE_RULE) -> Path:
    path = Path(path or config.NOTES_DIR / "finetune.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_notes(summary, best, metric, headline), encoding="utf-8")
    return path


def plot_history(records: dict, metric: str = SELECT_METRIC):
    """One line per run over the epochs; epoch 0 is the pretrained model. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt
    frame = history_frame(records)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for run, part in frame.groupby("run"):
        ax1.plot(part["epoch"], part[metric], marker="o", label=run)
        part = part[part["epoch"] > 0]
        ax2.plot(part["epoch"], part["train_loss"], linestyle="--", label=f"{run} train")
        ax2.plot(part["epoch"], part["val_loss"], marker="o", label=f"{run} val")
    ax1.set(title=f"validation {metric}", xlabel="epoch (0 = pretrained)")
    ax2.set(title="loss", xlabel="epoch")
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    return fig
