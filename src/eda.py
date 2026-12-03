"""M1.3 - Exploratory data analysis helpers. The notebook calls these and shows the results."""
import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.data import image_path


def count_table(df, col):
    """Count products per value of one column, with percentage. Missing values shown as '(missing)'."""
    counts = df[col].fillna("(missing)").value_counts()
    return pd.DataFrame({"count": counts, "percent": (100 * counts / len(df)).round(2)})


def rare_classes(df, col, min_count):
    """Values of `col` that have fewer than `min_count` products (sorted, rarest first)."""
    counts = df[col].value_counts()
    return counts[counts < min_count].sort_values()


def plot_counts(counts, title, out_path, top=None):
    """Horizontal bar chart of a count Series; saves a PNG and returns the figure."""
    if top:
        counts = counts.head(top)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(counts))))
    counts[::-1].plot.barh(ax=ax, color="#4C72B0")
    ax.set_title(title)
    ax.set_xlabel("number of products")
    for i, v in enumerate(counts[::-1]):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    return fig


def image_sizes(df, images_dir, sample=2000, seed=42):
    """Width/height/mode of a random sample of images (opening all 44k is slow)."""
    ids = df["id"].sample(min(sample, len(df)), random_state=seed)
    rows = []
    for i in ids:
        with Image.open(image_path(images_dir, i)) as im:
            rows.append({"id": i, "width": im.width, "height": im.height, "mode": im.mode})
    return pd.DataFrame(rows)


def image_grid(df, images_dir, col, classes, n_per_class, out_path, seed=42):
    """Grid of sample images: one row per class, n_per_class images per row. Saves a PNG."""
    rng = random.Random(seed)
    fig, axes = plt.subplots(len(classes), n_per_class,
                             figsize=(1.6 * n_per_class, 1.9 * len(classes)))
    for r, cls in enumerate(classes):
        ids = df.loc[df[col] == cls, "id"].tolist()
        picks = rng.sample(ids, min(n_per_class, len(ids)))
        for c in range(n_per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                ax.imshow(Image.open(image_path(images_dir, picks[c])))
        axes[r, 0].set_title(cls, loc="left", fontsize=9)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    return fig