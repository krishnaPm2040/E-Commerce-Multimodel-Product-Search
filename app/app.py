
"""
app/app.py — Multimodal Fashion Product Search

Results shown in horizontal rows: 4 big images per row.
Click any product -> enlarged view + multicolor variants below.
Includes match score bar, color chips, similarity buttons,
horizontal colour swatches, and model performance comparison.

Run:
    python -m app.app
"""

import argparse
import base64
import html
import io
import os
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.theme import THEME, CSS
from src import config
from src.embed import load_clip_models
from src.index import ProductIndex
from src.metadata import load_metadata
from src.search import register_engine, search


# ============================================================
# CONFIGURATION
# ============================================================

TOP_K = 12
PREVIEW_COUNT = 9

EXAMPLES = [
    "red floral summer dress",
    "black running shoes for men",
    "office bag women brown",
    "kids winter jacket",
    "men's blue denim jacket",
    "gold wrist watch",
]

MODELS = {
    "Pretrained": ("pretrained", False),
    "Fine-tuned": ("finetuned", False),
    "Fine-tuned + filters": ("finetuned", True),
}

CHIP_COLOURS = {
    "applied": "#55306A",
    "shown": "#E9DDEE",
    "dropped": "#FF5A4E",
}

LABELS = {
    "articleType": "category",
    "baseColour": "colour",
    "gender": "gender",
    "season": "season",
    "usage": "usage",
}

VARIANT_COLOURS = [
    ("Red", "#C8302C"),
    ("Black", "#232326"),
    ("Navy Blue", "#22305A"),
    ("White", "#F7F6F2"),
    ("Blue", "#2F5FB3"),
    ("Green", "#3F7D4A"),
    ("Brown", "#7A5233"),
    ("Pink", "#E889A8"),
]

COLOUR_HEX_MAP = {
    "Red": "#C8302C",
    "Black": "#232326",
    "Navy Blue": "#22305A",
    "White": "#F7F6F2",
    "Blue": "#2F5FB3",
    "Green": "#3F7D4A",
    "Brown": "#7A5233",
    "Pink": "#E889A8",
    "Yellow": "#E9C33B",
    "Gold": "#C9A24A",
    "Silver": "#C0C4C8",
    "Maroon": "#6D1F2A",
    "Olive": "#6B6B2E",
    "Beige": "#D9C7A5",
    "Tan": "#B98552",
    "Grey": "#8A8D91",
    "Any": "#ffffff",
}


# ============================================================
# MODEL PERFORMANCE DATA
# AUTO TEST SET — 4,445 QUERIES
# Source:
# https://github.com/krishnaPm2040/E-Commerce-Multimodel-Product-Search
# ============================================================

MODEL_PERFORMANCE = {
    "Pretrained CLIP": {
        "Recall@5": 55.25,
        "Recall@10": 70.33,
        "MRR": 34.34,
        "nDCG@10": 21.82,
    },
    "Fine-tuned CLIP": {
        "Recall@5": 88.35,
        "Recall@10": 93.32,
        "MRR": 73.96,
        "nDCG@10": 61.79,
    },
}


def model_performance_html():
    """Render the actual AUTO test-set model comparison."""

    metrics = [
        "Recall@5",
        "Recall@10",
        "MRR",
        "nDCG@10",
    ]

    pretrained = MODEL_PERFORMANCE["Pretrained CLIP"]
    finetuned = MODEL_PERFORMANCE["Fine-tuned CLIP"]

    rows = []

    for metric in metrics:
        base = pretrained[metric]
        fine = finetuned[metric]
        improvement = fine - base

        rows.append(
            f"""
            <div class="performance-metric">

                <div class="performance-metric__header">
                    <span class="performance-metric__name">
                        {metric}
                    </span>

                    <span class="performance-metric__improvement">
                        +{improvement:.2f} percentage points
                    </span>
                </div>

                <div class="performance-model-row">
                    <span class="performance-model-label">
                        Pretrained
                    </span>

                    <div class="performance-track">
                        <div
                            class="performance-fill performance-fill--base"
                            style="width:{base}%"
                        ></div>
                    </div>

                    <span class="performance-value">
                        {base:.2f}%
                    </span>
                </div>

                <div class="performance-model-row">
                    <span class="performance-model-label">
                        Fine-tuned
                    </span>

                    <div class="performance-track">
                        <div
                            class="performance-fill performance-fill--fine"
                            style="width:{fine}%"
                        ></div>
                    </div>

                    <span class="performance-value">
                        {fine:.2f}%
                    </span>
                </div>

            </div>
            """
        )

    return f"""
    <section class="performance-panel">

        <div class="performance-heading">

            <div>
                <div class="performance-eyebrow">
                    MODEL EVALUATION
                </div>

                <h3>Model Performance</h3>

                <p>
                    Pretrained CLIP vs Fine-tuned CLIP
                </p>
            </div>

            <div class="performance-dataset">
                <strong>4,445</strong>
                <span>AUTO test queries</span>
            </div>

        </div>

        <div class="performance-legend">

            <span>
                <i class="performance-legend-dot performance-legend-dot--base"></i>
                Pretrained CLIP
            </span>

            <span>
                <i class="performance-legend-dot performance-legend-dot--fine"></i>
                Fine-tuned CLIP
            </span>

        </div>

        <div class="performance-metrics">
            {''.join(rows)}
        </div>

        <div class="performance-footer">
            Evaluation metrics are from the project's AUTO test-set
            results. These are retrieval metrics, not individual
            product match scores.
        </div>

        <div class="performance-source">
            <a
                href="https://github.com/krishnaPm2040/E-Commerce-Multimodel-Product-Search/blob/Master/results/baseline_auto.json"
                target="_blank"
                rel="noopener noreferrer"
            >
                Pretrained results
            </a>

            <span>·</span>

            <a
                href="https://github.com/krishnaPm2040/E-Commerce-Multimodel-Product-Search/blob/Master/results/ft_auto.json"
                target="_blank"
                rel="noopener noreferrer"
            >
                Fine-tuned results
            </a>
        </div>

    </section>
    """


# ============================================================
# MODEL LOADING
# ============================================================

def resolve_checkpoint():
    candidates = [
        getattr(config, "MODEL_DIR", None),
        ROOT / "models" / "clip-fashion",
    ]

    for folder in candidates:
        if folder is None:
            continue

        checkpoint = Path(folder) / "best.pt"

        if checkpoint.exists():
            return checkpoint

    repo = os.getenv("HF_MODEL_REPO")

    if repo:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=repo,
                filename=os.getenv("HF_MODEL_FILE", "best.pt"),
            )
        )

    return None


def aligned_metadata(index):
    meta = load_metadata(index.ids).copy()
    meta["id"] = meta["id"].astype(str)

    order = {
        str(pid): i
        for i, pid in enumerate(index.ids)
    }

    meta["_row"] = meta["id"].map(order)

    meta = (
        meta.dropna(subset=["_row"])
        .sort_values("_row")
        .drop(columns="_row")
        .reset_index(drop=True)
    )

    return meta


def load_engines(default_model):
    engines = {}

    def load_finetuned():
        checkpoint = resolve_checkpoint()

        if checkpoint is None:
            raise FileNotFoundError(
                "Fine-tuned checkpoint not found: "
                "models/clip-fashion/best.pt"
            )

        enc_img, enc_txt, _ = load_clip_models(
            checkpoint=checkpoint
        )

        index = ProductIndex.from_files(
            enc_img,
            enc_txt,
            emb_path=config.FT_EMB,
            ids_path=config.FT_IDS,
        )

        return index, aligned_metadata(index)

    def load_pretrained():
        enc_img, enc_txt, _ = load_clip_models(
            checkpoint=None
        )

        index = ProductIndex.from_files(
            enc_img,
            enc_txt,
            emb_path=config.BASE_EMB,
            ids_path=config.BASE_IDS,
        )

        return index, aligned_metadata(index)

    loaders = {
        "finetuned": load_finetuned,
        "pretrained": load_pretrained,
    }

    for name, loader in loaders.items():
        try:
            index, metadata = loader()

            engines[name] = (index, metadata)

            register_engine(
                name,
                True,
                index,
                metadata,
            )

            print(
                f"[app] {name} model loaded successfully."
            )

        except Exception as exc:
            print(
                f"[app] {name} model unavailable: {exc}"
            )

            register_engine(
                name,
                False,
                None,
                None,
            )

    selected = engines.get(default_model)

    if selected is None:
        selected = engines.get("finetuned")

    if selected is None:
        selected = engines.get("pretrained")

    if selected is None:
        raise RuntimeError(
            "No CLIP search model could be loaded. "
            "Check your model and embedding files."
        )

    return engines, selected[1]


# ============================================================
# IMAGE HELPERS
# ============================================================

PLACEHOLDER = None


def placeholder():
    global PLACEHOLDER

    if PLACEHOLDER is None:
        PLACEHOLDER = Image.new(
            "RGB",
            (600, 800),
            (246, 238, 242),
        )

    return PLACEHOLDER


def image_path(product_id):
    folders = [
        getattr(config, "THUMBS_DIR", None),
        getattr(config, "IMAGES_DIR", None),
        ROOT / "data" / "images",
    ]

    try:
        filename = f"{int(product_id)}.jpg"
    except (TypeError, ValueError):
        return None

    for folder in folders:
        if folder is None:
            continue

        path = Path(folder) / filename

        if path.exists():
            return str(path)

    return None


def image_to_base64(img):
    if isinstance(img, str):
        path = img

        if not os.path.exists(path):
            img = placeholder()
        else:
            with Image.open(path) as opened:
                img = opened.convert("RGB")

    elif not isinstance(img, Image.Image):
        img = placeholder()

    buf = io.BytesIO()

    img.convert("RGB").save(
        buf,
        format="PNG",
    )

    data = base64.b64encode(
        buf.getvalue()
    ).decode("utf-8")

    return f"data:image/png;base64,{data}"


# ============================================================
# VARIANT HELPERS
# ============================================================

def variant_thumbnails(selected_id, selected_name):
    images = []
    captions = []

    img_path = image_path(selected_id)

    if img_path:
        with Image.open(img_path) as opened:
            selected_image = opened.convert("RGB")
    else:
        selected_image = placeholder()

    for name, hex_color in VARIANT_COLOURS:
        images.append(selected_image.copy())

        captions.append(
            f"{name} — {selected_name.split(' · ')[-1]}"
        )

    return images, captions


# ============================================================
# FILTERS AND CHIPS
# ============================================================

def get_filters(gender, article_type, colour):
    values = {
        "gender": gender,
        "articleType": article_type,
        "baseColour": colour,
    }

    return {
        key: value
        for key, value in values.items()
        if value and value != "Any"
    }


def make_chips(result, use_parsed_filters, manual_filters):
    chips = []

    for key, value in result.parsed.items():

        if key in manual_filters:
            state = "applied"

        elif key in result.relaxed:
            state = "dropped"

        elif use_parsed_filters:
            state = "applied"

        else:
            state = "shown"

        label = LABELS.get(key, key)

        chips.append(
            (f"{label}: {value}", state)
        )

    return chips


# ============================================================
# RESULTS RENDERING
# ============================================================

def render_results(
    result,
    use_parsed_filters,
    manual_filters,
    started,
    query_title,
):
    ms = result.ms or {}

    engine_ms = (
        ms.get("encode", 0.0)
        + ms.get("search", 0.0)
    )

    total_ms = (
        time.perf_counter() - started
    ) * 1000

    timing = (
        f"{engine_ms:.0f} ms engine · "
        f"{total_ms:.0f} ms total"
    )

    chips = make_chips(
        result,
        use_parsed_filters,
        manual_filters,
    )

    count = len(result.items)

    heading = (
        f"## {count} results for “{query_title}”"
        if query_title
        else f"## {count} similar products"
    )

    if getattr(result, "strict_empty", False):

        selected = " + ".join(
            f"{LABELS.get(key, key)} {value}"
            for key, value in manual_filters.items()
        )

        message = (
            f"**No products match {selected}.** "
            "Your selected filters are strict. "
            "Clear a filter to see more results."
        )

        return (
            [],
            [],
            chips,
            message,
            [],
            timing,
            heading,
            [],
            gr.update(visible=False),
        )

    if not result.items:
        return (
            [],
            [],
            chips,
            "No results found. Try another query or image.",
            [],
            timing,
            heading,
            [],
            gr.update(visible=False),
        )

    all_gallery_items = []
    shown_ids = []

    for hit in result.items:

        caption = str(hit.name)

        path = image_path(hit.id)

        image = (
            path
            if path
            else placeholder()
        )

        all_gallery_items.append((
            image,
            caption,
            hit.id,
            hit.score,
            hit.colour,
            hit.gender,
            hit.article_type,
        ))

        shown_ids.append(hit.id)

    preview_items = all_gallery_items[:PREVIEW_COUNT]

    message = result.note or ""

    has_more = (
        len(all_gallery_items) > PREVIEW_COUNT
    )

    return (
        preview_items,
        chips,
        message,
        shown_ids,
        timing,
        None,
        heading,
        all_gallery_items,
        gr.update(visible=has_more),
    )


# ============================================================
# PRODUCT CARD HTML — FOUR IMAGES PER ROW
# ============================================================
def product_cards_html(items):
    """
    Display product cards in horizontal rows.

    Shows:
        Product image
        Product rank
        Brand name
        Product name
        Color information
        Actual CLIP cosine similarity (example: 0.945)
        Similarity indicator bar
    """

    if not items:
        return """
        <div style="
            text-align:center;
            color:#8C8490;
            padding:40px;
        ">
            No products to display.
        </div>
        """

    cards = []

    for idx, (
        image,
        caption,
        product_id,
        score,
        colour,
        gender,
        article_type,
    ) in enumerate(items):

        src = image_to_base64(image)

        safe_caption = html.escape(
            str(caption),
            quote=True,
        )

        safe_id = int(product_id)

        brand = (
            safe_caption.split(" · ")[0]
            if " · " in safe_caption
            else "Fashion"
        )

        colour_hex = COLOUR_HEX_MAP.get(
            colour,
            "#999999",
        )

        # Use the actual similarity score returned by CLIP.
        similarity_score = float(score)

        # Display the original score without percentage conversion.
        similarity_display = f"{similarity_score:.3f}"

        # Bar width is only a visual representation.
        # It does not modify the displayed similarity score.
        bar_width = max(
            0.0,
            min(100.0, similarity_score * 100.0),
        )

        chips_text = (
            f"{colour} · {gender} · {article_type}"
        )

        cards.append(
            f"""
            <div
                class="product-card"
                onclick="selectProduct({safe_id})"
                data-product-id="{safe_id}"
            >

                <div class="product-card__rank">
                    #{idx + 1}
                </div>

                <div class="product-card__image-wrap">

                    <img
                        class="product-card__img"
                        src="{src}"
                        alt="{safe_caption}"
                        loading="lazy"
                    >

                    <button
                        class="similar-btn"
                        onclick="event.stopPropagation(); similarProduct({safe_id})"
                        title="Find similar"
                    >
                        ⇄
                    </button>

                </div>

                <div class="product-card__body">

                    <div class="product-card__brand">
                        {brand}
                    </div>

                    <div class="product-card__name">
                        {safe_caption}
                    </div>

                    <div class="product-card__match-chip">

                        <span
                            class="chip-dot"
                            style="background:{colour_hex};"
                        ></span>

                        <span>
                            {html.escape(chips_text)}
                        </span>

                    </div>

                    <div class="product-card__score-row">

                        <span class="score-label">
                            CLIP Similarity
                        </span>

                        <span class="score-value">
                            {similarity_display}
                        </span>

                    </div>

                    <div class="score-bar">

                        <div
                            class="score-fill"
                            style="width:{bar_width:.2f}%;"
                        ></div>

                    </div>

                </div>

            </div>
            """
        )

    return f"""
    <div class="product-grid">
        {''.join(cards)}
    </div>
    """


# ============================================================
# ENLARGED PRODUCT VIEW
# ============================================================

def enlarged_view_html(
    selected_id,
    selected_name,
    variant_images,
    variant_captions,
):
    if selected_id is None:
        return ""

    selected_path = image_path(selected_id)

    main_src = image_to_base64(
        selected_path
        if selected_path
        else placeholder()
    )

    variant_html = ""

    for v_img, v_cap in zip(
        variant_images,
        variant_captions,
    ):

        v_src = image_to_base64(v_img)

        safe_caption = html.escape(
            str(v_cap),
            quote=True,
        )

        variant_html += f"""
        <div
            class="variant-thumb"
            onclick="selectVariant('{v_src}')"
        >

            <img
                src="{v_src}"
                alt="{safe_caption}"
            >

            <div class="variant-caption">
                {safe_caption}
            </div>

        </div>
        """

    safe_name = html.escape(
        str(selected_name),
        quote=True,
    )

    return f"""
    <div class="enlarged-panel">

        <button
            class="enlarged-close"
            onclick="closeEnlarged()"
        >
            ×
        </button>

        <div class="enlarged-main">

            <img
                class="enlarged-img"
                src="{main_src}"
                alt="{safe_name}"
            >

        </div>

        <div class="enlarged-info">

            <div class="enlarged-name">
                {safe_name}
            </div>

            <div class="enlarged-variants-label">
                Multicolor Variants
            </div>

            <div class="enlarged-variants">
                {variant_html}
            </div>

        </div>

    </div>
    """


# ============================================================
# SEARCH HANDLERS
# ============================================================

def run_search(
    mode,
    query,
    uploaded_image,
    gender,
    article_type,
    colour,
    model_label,
    exclude_id=None,
):
    started = time.perf_counter()

    manual_filters = get_filters(
        gender,
        article_type,
        colour,
    )

    model_name, use_parsed_filters = MODELS[model_label]

    if mode == "text":

        if not query or not str(query).strip():
            raise gr.Error(
                "Enter a search query, for example: "
                "red floral summer dress."
            )

        query = str(query).strip()

        result = search(
            text=query,
            filters=manual_filters,
            model=model_name,
            use_parsed_filters=use_parsed_filters,
            k=TOP_K,
        )

        title = query

        last_search_data = {
            "mode": "text",
            "query": query,
            "exclude_id": None,
            "image": None,
        }

    else:

        if uploaded_image is None:
            raise gr.Error(
                "Upload an image or select a sample product first."
            )

        if not isinstance(uploaded_image, Image.Image):
            uploaded_image = Image.fromarray(
                np.asarray(uploaded_image)
            ).convert("RGB")

        uploaded_image = uploaded_image.convert("RGB")

        result = search(
            image=uploaded_image,
            filters=manual_filters,
            model=model_name,
            use_parsed_filters=use_parsed_filters,
            exclude_id=exclude_id,
            k=TOP_K,
        )

        title = "photo search"

        last_search_data = {
            "mode": "photo",
            "query": "",
            "exclude_id": exclude_id,
            "image": uploaded_image.copy(),
        }

    (
        preview_items,
        chips,
        message,
        ids,
        timing,
        _,
        heading,
        all_items,
        view_all_update,
    ) = render_results(
        result,
        use_parsed_filters,
        manual_filters,
        started,
        title,
    )

    grid_html = product_cards_html(
        preview_items
    )

    return (
        grid_html,
        chips,
        message,
        ids,
        timing,
        last_search_data,
        heading,
        all_items,
        view_all_update,
        "",
    )


def run_text(
    query,
    gender,
    article_type,
    colour,
    model_label,
):
    return run_search(
        "text",
        query,
        None,
        gender,
        article_type,
        colour,
        model_label,
    )


def run_image(
    uploaded_image,
    gender,
    article_type,
    colour,
    model_label,
    last_search,
):
    return run_search(
        "photo",
        None,
        uploaded_image,
        gender,
        article_type,
        colour,
        model_label,
        exclude_id=None,
    )


# ============================================================
# VIEW ALL RESULTS
# ============================================================

def show_all_results(all_results):
    """
    Display every returned search result.

    Uses the original product IDs stored with the cards.
    Does not execute another CLIP search.
    """

    if not all_results:
        return (
            gr.update(),
            gr.update(visible=False),
        )

    grid_html = product_cards_html(
        all_results
    )

    return (
        grid_html,
        gr.update(visible=False),
    )


# ============================================================
# FILTER / MODEL CHANGE
# ============================================================

def rerun_on_change(
    query,
    uploaded_image,
    gender,
    article_type,
    colour,
    model_label,
    last_search,
):
    last_search = last_search or {}

    previous_mode = last_search.get("mode")

    if previous_mode == "text":

        previous_query = last_search.get(
            "query",
            "",
        )

        if previous_query:
            return run_text(
                previous_query,
                gender,
                article_type,
                colour,
                model_label,
            )

    elif previous_mode == "photo":

        previous_image = last_search.get("image")

        if previous_image is None:
            previous_image = uploaded_image

        if previous_image is not None:
            return run_search(
                "photo",
                None,
                previous_image,
                gender,
                article_type,
                colour,
                model_label,
                exclude_id=last_search.get("exclude_id"),
            )

    empty = gr.update()

    return (
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        "",
    )


# ============================================================
# SELECT PRODUCT — ENLARGED VIEW
# ============================================================

def select_product(
    selected_id,
    gender,
    article_type,
    colour,
    model_label,
):
    if selected_id is None:
        return ("",) * 10

    try:
        selected_id = int(selected_id)
    except (TypeError, ValueError):
        raise gr.Warning("Invalid product selection.")

    img_path = image_path(selected_id)

    if img_path is None:
        raise gr.Warning(
            "The selected product image is missing."
        )

    with Image.open(img_path) as opened:
        image = opened.convert("RGB")

    try:
        meta = load_metadata(
            np.array([selected_id], dtype=object)
        )

        name = str(
            meta.iloc[0].get(
                "productDisplayName",
                f"Product {selected_id}",
            )
        )

    except Exception:
        name = f"Product {selected_id}"

    variant_images, variant_captions = variant_thumbnails(
        selected_id,
        name,
    )

    enlarged = enlarged_view_html(
        selected_id,
        name,
        variant_images,
        variant_captions,
    )

    empty = gr.update()

    return (
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        enlarged,
    )


# ============================================================
# FIND SIMILAR
# ============================================================

def find_similar(
    shown_ids,
    gender,
    article_type,
    colour,
    model_label,
    event: gr.SelectData,
):
    try:
        index = event.index

        if isinstance(index, tuple):
            index = index[0]

        product_id = int(shown_ids[index])

    except (TypeError, IndexError, ValueError):
        raise gr.Warning(
            "Please search again. "
            "This result is no longer available."
        )

    path = image_path(product_id)

    if path is None:
        raise gr.Warning(
            "The selected product image is missing."
        )

    with Image.open(path) as opened:
        image = opened.convert("RGB")

    return run_search(
        "photo",
        None,
        image,
        gender,
        article_type,
        colour,
        model_label,
        exclude_id=product_id,
    )


def clear_filters():
    return "Any", "Any", "Any"


# ============================================================
# PRODUCT GRID CSS — FOUR IMAGES PER ROW
# ============================================================

PRODUCT_CSS = """

/* =========================================
   PRODUCT GRID
   FOUR HORIZONTAL COLUMNS
========================================= */

.product-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 22px;
    width: 100%;
    align-items: stretch;
}

.product-card {
    border: 1px solid #382D3D;
    border-radius: 18px;
    background: #211B24;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    cursor: pointer;
    min-width: 0;
    transition:
        transform 0.2s ease,
        border-color 0.2s ease;
}

.product-card:hover {
    transform: translateY(-4px);
    border-color: #FF5A4E;
}

.product-card__rank {
    background: #3B1F4A;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 700;
    padding: 7px 12px;
    border-radius: 0 0 10px 0;
    align-self: flex-start;
}

/* Product image container */

.product-card__image-wrap {
    width: 100%;
    height: 340px;
    padding: 12px;
    box-sizing: border-box;
    background: #F6EEF2;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
}

.product-card__img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}

/* Similarity button on image */

.similar-btn {
    position: absolute;
    bottom: 12px;
    right: 12px;
    width: 34px;
    height: 34px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.25);
    background: #211B24;
    color: #FFFFFF;
    font-size: 14px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
}

.similar-btn:hover {
    background: #FF5A4E;
    border-color: #FF5A4E;
}

/* Product details */

.product-card__body {
    padding: 14px;
    flex: 1;
    display: flex;
    flex-direction: column;
}

.product-card__brand {
    font-size: 12px;
    font-weight: 700;
    color: #B8ADB9;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 7px;
}

.product-card__name {
    font-size: 15px;
    color: #F0EAF1;
    line-height: 1.5;
    overflow-wrap: anywhere;
    margin-bottom: 10px;
}

/* Color chip row */

.product-card__match-chip {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
}

.chip-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    border: 1px solid rgba(0,0,0,0.3);
    box-shadow: 0 0 0 1px rgba(255,255,255,0.1);
}

.product-card__match-chip span:last-child {
    font-size: 12px;
    color: #B8ADB9;
}

/* Match score bar */

.product-card__score-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
}

.score-label {
    font-size: 11px;
    color: #8C8490;
}

.score-value {
    font-size: 12px;
    font-weight: 700;
    color: #FF5A4E;
}

.score-bar {
    height: 5px;
    background: #382D3D;
    border-radius: 3px;
    overflow: hidden;
}

.score-fill {
    height: 100%;
    background: linear-gradient(90deg, #3B1F4A, #FF5A4E);
    border-radius: 3px;
    transition: width 0.5s ease;
}

/* =========================================
   FILTER PANEL
========================================= */

#filter-panel h3 {
    color: #FFFFFF !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    margin: 0 !important;
}

#filter-row {
    align-items: center !important;
    gap: 14px !important;
    flex-wrap: wrap !important;
}

#filter-row label,
#filter-row span {
    color: #D7CBD9 !important;
    font-size: 12px !important;
}

/* Pill radios for Gender and Model */

#gender-filter .wrap,
#model-filter .wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
}

#gender-filter label,
#model-filter label {
    background: #211B24 !important;
    border: 1px solid #3D3342 !important;
    border-radius: 999px !important;
    padding: 7px 14px !important;
    cursor: pointer !important;
    font-size: 13px !important;
    color: #D7CBD9 !important;
    margin: 0 !important;
}

#gender-filter label:has(input:checked),
#model-filter label:has(input:checked) {
    background: #55306A !important;
    border-color: #80558F !important;
    color: #FFFFFF !important;
}

/* =========================================
   COLOUR SWATCHES — SINGLE HORIZONTAL ROW
   Horizontal scrolling on narrow screens.
========================================= */

#colour-swatches {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 10px !important;

    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;

    overflow-x: auto !important;
    overflow-y: hidden !important;

    white-space: nowrap !important;
    padding: 8px 5px 12px 5px !important;
    box-sizing: border-box !important;

    scrollbar-width: thin;
    scrollbar-color: #80558F #211B24;
    -webkit-overflow-scrolling: touch;
}

#colour-swatches::-webkit-scrollbar {
    height: 5px;
}

#colour-swatches::-webkit-scrollbar-track {
    background: #211B24;
    border-radius: 10px;
}

#colour-swatches::-webkit-scrollbar-thumb {
    background: #80558F;
    border-radius: 10px;
}

#colour-swatches .colour-swatch {
    flex: 0 0 26px !important;
    width: 26px !important;
    min-width: 26px !important;
    max-width: 26px !important;
    height: 26px !important;
    min-height: 26px !important;

    display: inline-block !important;
    padding: 0 !important;

    border-radius: 50% !important;
    border: 2px solid #211B24 !important;
    box-shadow: 0 0 0 1px rgba(255,255,255,0.1);

    cursor: pointer !important;
}

#colour-swatches .colour-swatch.active {
    border-color: #FF5A4E !important;
    box-shadow: 0 0 0 3px rgba(255,90,78,0.4) !important;
}

#clear-filters {
    background: transparent !important;
    color: #FF8A82 !important;
    border: 1px solid #6A3E46 !important;
    border-radius: 999px !important;
    font-size: 12px !important;
    align-self: flex-end !important;
    margin-left: auto !important;
}

/* =========================================
   MODEL PERFORMANCE PANEL
========================================= */

.performance-panel {
    width: 100%;
    box-sizing: border-box;
    margin: 0 0 24px 0;
    padding: 22px;
    background: #211B24;
    border: 1px solid #382D3D;
    border-radius: 18px;
    color: #F0EAF1;
}

.performance-heading {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 20px;
    margin-bottom: 18px;
}

.performance-eyebrow {
    color: #FF8A82;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.13em;
    margin-bottom: 7px;
}

.performance-heading h3 {
    font-size: 21px;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 5px 0;
}

.performance-heading p {
    color: #B8ADB9;
    font-size: 13px;
    margin: 0;
}

.performance-dataset {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    flex-shrink: 0;
}

.performance-dataset strong {
    color: #FF8A82;
    font-size: 23px;
    line-height: 1.2;
}

.performance-dataset span {
    color: #B8ADB9;
    font-size: 11px;
}

.performance-legend {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 18px;
    padding-bottom: 14px;
    border-bottom: 1px solid #382D3D;
    margin-bottom: 14px;
}

.performance-legend span {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #D7CBD9;
    font-size: 12px;
}

.performance-legend-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
}

.performance-legend-dot--base {
    background: #80558F;
}

.performance-legend-dot--fine {
    background: #FF5A4E;
}

.performance-metrics {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px 28px;
}

.performance-metric {
    min-width: 0;
}

.performance-metric__header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
}

.performance-metric__name {
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
}

.performance-metric__improvement {
    color: #FF8A82;
    font-size: 10px;
    font-weight: 700;
    text-align: right;
}

.performance-model-row {
    display: grid;
    grid-template-columns: 82px minmax(0, 1fr) 48px;
    align-items: center;
    gap: 9px;
    margin: 8px 0;
}

.performance-model-label {
    color: #B8ADB9;
    font-size: 10px;
}

.performance-track {
    width: 100%;
    height: 8px;
    background: #382D3D;
    border-radius: 20px;
    overflow: hidden;
}

.performance-fill {
    height: 100%;
    border-radius: 20px;
    transition: width 0.5s ease;
}

.performance-fill--base {
    background: #80558F;
}

.performance-fill--fine {
    background: #FF5A4E;
}

.performance-value {
    color: #F0EAF1;
    font-size: 11px;
    font-weight: 700;
    text-align: right;
    font-variant-numeric: tabular-nums;
}

.performance-footer {
    margin-top: 18px;
    padding-top: 12px;
    border-top: 1px solid #382D3D;
    color: #8C8490;
    font-size: 11px;
    line-height: 1.6;
}

.performance-source {
    display: flex;
    gap: 8px;
    margin-top: 9px;
    font-size: 11px;
}

.performance-source a {
    color: #FF8A82 !important;
    text-decoration: none !important;
}

.performance-source a:hover {
    text-decoration: underline !important;
}

/* =========================================
   ENLARGED PRODUCT VIEW
========================================= */

.enlarged-panel {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.85);
    z-index: 9999;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 40px;
    box-sizing: border-box;
}

.enlarged-close {
    position: absolute;
    top: 20px;
    right: 20px;
    background: transparent;
    border: none;
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 300;
    cursor: pointer;
    width: 44px;
    height: 44px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}

.enlarged-close:hover {
    background: rgba(255, 255, 255, 0.1);
}

.enlarged-main {
    flex: 0 0 auto;
    max-width: 55%;
    max-height: 85vh;
    display: flex;
    align-items: center;
    justify-content: center;
}

.enlarged-img {
    max-width: 100%;
    max-height: 85vh;
    object-fit: contain;
    border-radius: 14px;
    background: #FFFFFF;
    padding: 16px;
    box-sizing: border-box;
}

.enlarged-info {
    flex: 0 0 auto;
    max-width: 35%;
    padding-left: 35px;
    color: #FFFFFF;
}

.enlarged-name {
    font-family: 'Instrument Serif', serif;
    font-size: 24px;
    font-weight: 400;
    margin-bottom: 18px;
    line-height: 1.3;
}

.enlarged-variants-label {
    font-size: 13px;
    font-weight: 600;
    color: #B8ADB9;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 12px;
}

.enlarged-variants {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.variant-thumb {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    cursor: pointer;
}

.variant-thumb img {
    width: 110px;
    height: 150px;
    object-fit: contain;
    background: #211B24;
    border: 1px solid #382D3D;
    border-radius: 12px;
}

.variant-thumb img:hover {
    border-color: #FF5A4E;
}

.variant-caption {
    font-size: 12px;
    color: #B8ADB9;
    text-align: center;
    width: 110px;
}

/* =========================================
   RESPONSIVE LAYOUT
========================================= */

@media (max-width: 1000px) {
    .product-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 16px;
    }

    .product-card__image-wrap {
        height: 300px;
    }
}

@media (max-width: 700px) {
    .product-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
    }

    .product-card__image-wrap {
        height: 260px;
    }

    .performance-panel {
        padding: 16px;
    }

    .performance-metrics {
        grid-template-columns: 1fr;
    }

    .enlarged-panel {
        flex-direction: column;
        overflow-y: auto;
    }

    .enlarged-main,
    .enlarged-info {
        max-width: 100%;
    }

    .enlarged-info {
        padding: 20px 0;
    }
}

@media (max-width: 450px) {
    .product-grid {
        grid-template-columns: repeat(1, minmax(0, 1fr));
    }

    .product-card__image-wrap {
        height: 320px;
    }

    .performance-heading {
        flex-direction: column;
    }

    .performance-dataset {
        align-items: flex-start;
    }

    .performance-model-row {
        grid-template-columns: 70px minmax(0, 1fr) 45px;
        gap: 6px;
    }
}

"""


# ============================================================
# BUILD GRADIO PAGE
# ============================================================

def build_demo(metadata):

    genders = (
        ["Any"]
        + sorted(
            metadata["gender"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

    categories = (
        ["Any"]
        + metadata["articleType"]
        .value_counts()
        .index.astype(str)
        .tolist()
    )

    colours = (
        ["Any"]
        + metadata["baseColour"]
        .value_counts()
        .index.astype(str)
        .tolist()
    )

    full_css = CSS + "\n" + PRODUCT_CSS

    with gr.Blocks(
        title="Lookbook Search",
        css=full_css,
        theme=THEME,
    ) as demo:

        # ---------- STATES ----------

        shown_ids = gr.State([])

        last_search = gr.State({})

        all_results_state = gr.State([])

        # ---------- HERO ----------

        with gr.Column(elem_id="hero"):

            with gr.Tabs() as tabs:

                # ---------- TEXT SEARCH ----------

                with gr.Tab("Text", id=0):

                    with gr.Row(elem_id="searchbar"):

                        query = gr.Textbox(
                            show_label=False,
                            container=False,
                            placeholder=(
                                "Describe the product "
                                "you are looking for..."
                            ),
                            scale=6,
                        )

                        search_button = gr.Button(
                            "✦ Search",
                            variant="primary",
                            scale=1,
                            elem_id="search-button",
                        )

                    gr.Examples(
                        EXAMPLES,
                        inputs=query,
                        label="Popular searches",
                    )

                # ---------- PHOTO SEARCH ----------

                with gr.Tab("Photo", id=1):

                    with gr.Row(elem_id="image-search-row"):

                        uploaded_image = gr.Image(
                            type="pil",
                            sources=[
                                "upload",
                                "webcam",
                                "clipboard",
                            ],
                            label="Drop or choose a photo",
                            height=190,
                            scale=3,
                            elem_id="image-upload",
                        )

                        image_button = gr.Button(
                            "✦ Find Similar",
                            variant="primary",
                            scale=1,
                            elem_id="image-search-button",
                        )

        # ---------- FILTER PANEL ----------

        with gr.Column(elem_id="filter-panel"):

            gr.Markdown("### Refine your search")

            with gr.Row(elem_id="filter-row"):

                gender = gr.Radio(
                    choices=genders,
                    value="Any",
                    label="Gender",
                    scale=2,
                    elem_id="gender-filter",
                )

                article_type = gr.Dropdown(
                    choices=categories,
                    value="Any",
                    label="Category",
                    scale=2,
                    elem_id="category-filter",
                )

                # Colour swatches: horizontal scrolling row.
                gr.HTML("""
                <div class="colour-filter-wrapper">

                    <span style="
                        color:#D7CBD9;
                        font-size:12px;
                        margin-right:8px;
                    ">
                        Colour
                    </span>

                    <div
                        class="colour-swatches"
                        id="colour-swatches"
                    >

                        <button
                            type="button"
                            class="colour-swatch active"
                            data-value="Any"
                            aria-label="Any colour"
                            style="background:#ffffff;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Red"
                            aria-label="Red"
                            style="background:#C8302C;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Black"
                            aria-label="Black"
                            style="background:#232326;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Navy Blue"
                            aria-label="Navy Blue"
                            style="background:#22305A;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="White"
                            aria-label="White"
                            style="background:#F7F6F2;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Blue"
                            aria-label="Blue"
                            style="background:#2F5FB3;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Green"
                            aria-label="Green"
                            style="background:#3F7D4A;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Brown"
                            aria-label="Brown"
                            style="background:#7A5233;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Pink"
                            aria-label="Pink"
                            style="background:#E889A8;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Yellow"
                            aria-label="Yellow"
                            style="background:#E9C33B;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Gold"
                            aria-label="Gold"
                            style="background:#C9A24A;"
                        ></button>

                        <button
                            type="button"
                            class="colour-swatch"
                            data-value="Silver"
                            aria-label="Silver"
                            style="background:#C0C4C8;"
                        ></button>

                    </div>
                </div>

                <input
                    type="hidden"
                    id="colour-value"
                    value="Any"
                />
                """)

                colour = gr.Dropdown(
                    choices=colours,
                    value="Any",
                    label="Colour",
                    scale=2,
                    elem_id="colour-filter",
                    visible=False,
                )

                model = gr.Radio(
                    choices=list(MODELS.keys()),
                    value="Fine-tuned + filters",
                    label="Model",
                    scale=3,
                    elem_id="model-filter",
                )

                clear_button = gr.Button(
                    "Clear filters",
                    scale=1,
                    elem_id="clear-filters",
                )

        # ---------- RESULTS PANEL ----------

        with gr.Column(elem_id="results-panel"):

            # Model performance comparison.
            # These are fixed AUTO test-set evaluation results.
            gr.HTML(
                model_performance_html(),
                elem_id="model-performance",
            )

            with gr.Row(elem_id="results-heading-row"):

                result_heading = gr.Markdown(
                    "## Curated Matches",
                    elem_id="result-heading",
                    scale=4,
                )

                timing = gr.Markdown(
                    "",
                    scale=1,
                )

            parsed = gr.HighlightedText(
                label="Understood from your query",
                show_legend=False,
                combine_adjacent=False,
                color_map=CHIP_COLOURS,
                elem_id="parsed",
            )

            result_note = gr.Markdown(
                "",
                elem_id="result-status",
            )

            gallery_html = gr.HTML(
                elem_id="results-grid",
                value='<div class="product-grid"></div>',
            )

            view_all_button = gr.Button(
                "View All Results",
                variant="primary",
                visible=False,
                elem_id="view-all-results",
            )

            enlarged_html = gr.HTML(
                elem_id="enlarged-panel",
                value="",
            )

        # ---------- EVENT OUTPUTS ----------

        outputs = [
            gallery_html,
            parsed,
            result_note,
            shown_ids,
            timing,
            last_search,
            result_heading,
            all_results_state,
            view_all_button,
            enlarged_html,
        ]

        controls = [
            gender,
            article_type,
            colour,
            model,
        ]

        # ---------- TEXT SEARCH ----------

        search_button.click(
            run_text,
            inputs=[
                query,
                gender,
                article_type,
                colour,
                model,
            ],
            outputs=outputs,
        )

        query.submit(
            run_text,
            inputs=[
                query,
                gender,
                article_type,
                colour,
                model,
            ],
            outputs=outputs,
        )

        # ---------- IMAGE SEARCH ----------

        image_button.click(
            run_image,
            inputs=[
                uploaded_image,
                gender,
                article_type,
                colour,
                model,
                last_search,
            ],
            outputs=outputs,
        )

        # ---------- VIEW ALL RESULTS ----------

        view_all_button.click(
            show_all_results,
            inputs=[
                all_results_state,
            ],
            outputs=[
                gallery_html,
                view_all_button,
            ],
        )

        # ---------- FILTER / MODEL CHANGE ----------

        for control in controls:

            control.change(
                rerun_on_change,
                inputs=[
                    query,
                    uploaded_image,
                    gender,
                    article_type,
                    colour,
                    model,
                    last_search,
                ],
                outputs=outputs,
            )

        # ---------- CLEAR FILTERS ----------

        clear_button.click(
            clear_filters,
            outputs=[
                gender,
                article_type,
                colour,
            ],
        )

        # ---------- COLOUR SWATCH JS ----------

        gr.HTML("""
        <script>
        (function () {

            function initialiseColourSwatches() {

                const swatches = document.querySelectorAll(
                    '#colour-swatches .colour-swatch'
                );

                const hiddenInput = document.getElementById(
                    'colour-value'
                );

                swatches.forEach(function (sw) {

                    if (sw.dataset.listenerAttached === 'true') {
                        return;
                    }

                    sw.dataset.listenerAttached = 'true';

                    sw.addEventListener('click', function () {

                        swatches.forEach(function (item) {
                            item.classList.remove('active');
                        });

                        this.classList.add('active');

                        const val = this.getAttribute('data-value');

                        if (hiddenInput) {
                            hiddenInput.value = val;
                        }

                        // Update the hidden Gradio dropdown.
                        const dropdown = document.querySelector(
                            '#colour-filter'
                        );

                        if (dropdown) {

                            const input =
                                dropdown.querySelector('input') ||
                                dropdown.querySelector('select') ||
                                dropdown.querySelector('textarea');

                            if (input) {

                                const setter =
                                    Object.getOwnPropertyDescriptor(
                                        Object.getPrototypeOf(input),
                                        'value'
                                    );

                                if (setter && setter.set) {
                                    setter.set.call(input, val);
                                } else {
                                    input.value = val;
                                }

                                input.dispatchEvent(
                                    new Event('input', {
                                        bubbles: true
                                    })
                                );

                                input.dispatchEvent(
                                    new Event('change', {
                                        bubbles: true
                                    })
                                );
                            }
                        }
                    });
                });
            }

            if (document.readyState === 'loading') {
                document.addEventListener(
                    'DOMContentLoaded',
                    initialiseColourSwatches
                );
            } else {
                initialiseColourSwatches();
            }

            // Gradio may render components after page load.
            const observer = new MutationObserver(function () {
                initialiseColourSwatches();
            });

            observer.observe(document.body, {
                childList: true,
                subtree: true
            });

        })();


        window.selectProduct = function(pid) {

            const box = document.getElementById(
                'product-click-handler'
            );

            if (box) {

                const input = box.querySelector('input');

                if (input) {

                    const setter =
                        Object.getOwnPropertyDescriptor(
                            window.HTMLInputElement.prototype,
                            'value'
                        ).set;

                    setter.call(input, String(pid));

                    input.dispatchEvent(
                        new Event('input', {
                            bubbles: true
                        })
                    );

                    input.dispatchEvent(
                        new Event('change', {
                            bubbles: true
                        })
                    );
                }
            }
        };


        window.closeEnlarged = function() {

            const panel = document.querySelector(
                '#enlarged-panel .enlarged-panel'
            );

            if (panel) {
                panel.style.display = 'none';
            }
        };


        window.selectVariant = function(src) {

            const main = document.querySelector(
                '.enlarged-img'
            );

            if (main) {
                main.src = src;
            }
        };


        window.similarProduct = function(pid) {
            selectProduct(pid);
        };


        document.addEventListener('click', function(e) {

            const panel = document.querySelector(
                '#enlarged-panel .enlarged-panel'
            );

            if (panel && e.target === panel) {
                panel.style.display = 'none';
            }
        });

        </script>
        """)

        # ---------- PRODUCT CLICK HANDLER ----------

        product_click = gr.Textbox(
            visible=False,
            elem_id="product-click-handler",
        )

        product_click.change(
            select_product,
            inputs=[
                product_click,
                gender,
                article_type,
                colour,
                model,
            ],
            outputs=outputs,
        )

    return demo


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Multimodal Fashion Product Search"
    )

    parser.add_argument(
        "--model",
        choices=["pretrained", "finetuned"],
        default="finetuned",
    )

    parser.add_argument(
        "--share",
        action="store_true",
    )

    args = parser.parse_args()

    print("[app] Loading CLIP models and indexes...")

    engines, metadata = load_engines(
        args.model
    )

    print("[app] Building Lookbook Search interface...")

    demo = build_demo(metadata)

    print("[app] Starting Gradio application...")

    demo.launch(
        share=args.share,
        theme=THEME,
        css=CSS + "\n" + PRODUCT_CSS,
    )


if __name__ == "__main__":
    main()
