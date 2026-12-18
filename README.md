# E-Commerce Multimodal Product Search (Text + Image)

**A complete end-to-end system for searching fashion products using natural language queries ("red floral summer dress") or by uploading a reference photo. Compares pretrained CLIP vs fine-tuned CLIP vs fine-tuned CLIP + attribute filters with standard retrieval metrics.**


**🔗 Video:** [Watch the demo](demo/demo.mp4)
**🚀 Deployed App:** 
**📦 HF model Repository:**   https://huggingface.co/Krishna5537/fashion-clip-search/tree/main


## 📊 Project Overview

| Aspect | Details |
|--------|---------|
| **Project** | E-commerce: Multimodal Product Search (Text + Image) |
| **Domain** | E-commerce / Vision + NLP |
| **Dataset** | [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) — ~44k products with images + metadata |
| **Task** | Multimodal retrieval: text → image, image → image |
| **Metrics** | Recall@5, Recall@10, MRR, nDCG@10 |
| **Hardware** | Training: **GPU (T4)** • Inference & Index: **CPU** |
| **Stack** | Python, PyTorch, open_clip, FAISS, Gradio, MLflow/W&B |
| **Duration** | 7 days (planned) — **Days 1–6 Complete** |

---

## 🏗️ Repository Structure

```
├── app/                    # Gradio web application (Day 6)
│   ├── __init__.py
│   ├── app.py              # Main app entry point — text/image search, filters, model comparison
│   └── theme.py            # Custom plum/coral premium theme
├── data/                   # Dataset (NOT in git — download from Kaggle)
│   ├── styles.csv          # Raw metadata from Kaggle (44,446 rows)
│   ├── images/             # Product images from Kaggle (60×80 px)
│   ├── styles_clean.csv    # Cleaned metadata (44,441 products)
│   ├── captions.csv        # Generated text captions (5,201 distinct)
│   ├── split.json          # Train/val/test split (seed=42, 80/10/10)
│   ├── test_auto.csv       # Auto test set from test-split captions
│   ├── test_human.csv      # 100 hand-written queries with labelled rules
│   └── test_image.csv      # 50 test photos used as queries
├── embeddings/             # Vector embeddings (NOT in git — ~91 MB each)
│   ├── base.npy            # Pretrained CLIP embeddings (44,441 × 512)
│   ├── base_ids.npy        # Product IDs for base embeddings
│   ├── ft.npy              # Fine-tuned CLIP embeddings
│   └── ft_ids.npy          # Product IDs for fine-tuned embeddings
├── models/                 # Model checkpoints (NOT in git)
│   ├── clip-fashion/       # Best fine-tuned model
│   │   ├── best.pt         # Model weights (lr1e-5 run)
│   │   └── model_info.json # Selection metadata (validation-only)
│   └── runs/               # Training run logs
│       ├── epoch1/         # M4.1: 1-epoch smoke test
│       ├── lr1e-5/         # M4.2: Tracked 4-epoch run (chosen)
│       ├── lr1e-6/         # M4.3: Comparison run
│       └── lr1e-5-freeze-text/  # M4.3: Comparison run (frozen text encoder)
├── notebooks/              # Jupyter notebooks (call src/)
│   ├── 01_load.ipynb       # M1.2: Load & clean Kaggle data
│   ├── 02_eda.ipynb        # M1.3: Exploratory analysis (8 findings)
│   ├── 03_captions.ipynb   # M1.4: Build captions from labels
│   ├── 04_split.ipynb      # M1.5: Stratified train/val/test split
│   ├── 05_embed_base.ipynb # M2.1: Embed all images with pretrained CLIP
│   ├── 06_search_demo.ipynb# M2.2: FAISS search demo
│   ├── 07_baseline_auto.ipynb  # M2.4: Auto test set evaluation
│   ├── 08_baseline_human_image.ipynb  # M3.4: Human & image test sets
│   ├── 09_train_clip.ipynb # M4.1: Training loop check (1 epoch)
│   ├── 10_train_track.ipynb# M4.2: 4-epoch tracked run (W&B/MLflow)
│   ├── 11_compare_settings.ipynb  # M4.3: Compare LR/freeze settings
│   ├── 12_evaluate_finetuned.ipynb # M4.4: Evaluate best on all test sets
│   └── 13_Query understanding.ipynb # M5: Query parser dev & evaluation
├── results/                # Evaluation outputs (JSON)
│   ├── baseline_auto.json      # Pretrained CLIP on auto test set
│   ├── baseline_human.json     # Pretrained CLIP on human test set
│   ├── baseline_image.json     # Pretrained CLIP on image test set
│   ├── ft_auto.json            # Fine-tuned CLIP on auto test set
│   ├── ft_human.json           # Fine-tuned CLIP on human test set
│   ├── ft_image.json           # Fine-tuned CLIP on image test set
│   ├── eda/                    # EDA charts
│   ├── data_report.json        # Data cleaning summary
│   └── embed_base_run.json     # Embedding run metadata
├── src/                    # Source code
│   ├── __init__.py
│   ├── config.py           # All settings & paths (single source of truth)
│   ├── data.py             # Data loading & cleaning (M1.2)
│   ├── captions.py         # Caption generation from labels (M1.4)
│   ├── split.py            # Stratified train/val/test split (M1.5)
│   ├── embed.py            # CLIP embedding (base & fine-tuned) (M2.1, M4.4)
│   ├── index.py            # FAISS IndexFlatIP + search (M2.2)
│   ├── metrics.py          # Recall@k, MRR, nDCG@10 (M2.3)
│   ├── metadata.py         # Hit rules & label matching (M2.3)
│   ├── evaluate.py         # Auto test set evaluation (M2.4)
│   ├── testsets.py         # Human & image test set creation (M3.1–M3.3)
│   ├── train_clip.py       # Fine-tuning training loop (M4.1)
│   ├── finetune.py         # Experiment orchestration (M4.2–M4.3)
│   ├── ft_eval.py          # Fine-tuned model evaluation (M4.4)
│   ├── query_parse.py      # Query → attribute extraction (M5.1)
│   ├── search.py           # Hybrid search: CLIP + filters + fallback (M5.2, M6)
│   ├── record_results.py   # Write scores to Excel (M2.5)
│   ├── val_recall.py       # Validation Recall@10 callback (M4.2)
│   ├── tracking.py         # MLflow/W&B logging (M4.2)
│   └── tiny_clip.py        # CPU-only tiny CLIP for local tests
├── tests/                  # Pytest suite
│   ├── test_metrics.py
│   ├── test_metadata.py
│   └── test_data.py
├── notes/                  # Documentation
│   ├── finetune.md         # M4.3: Fine-tuning comparison notes
│   ├── errors.md           # M5.4: Error analysis (top 3 causes)
│   └── errors_detail.json  # M5.4: 20 failure cases with images
├── Multimodal_Product_Search.xlsx  # Results tracking spreadsheet
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project config (Python ≥3.12)
├── pytest.ini              # Pytest config
├── Dockerfile              # CPU container for deployment
├── docker-compose.yml      # Compose for local CPU deployment
├── DOCKER_README.md        # Docker deployment guide
├── .dockerignore
├── .gitignore
└── README.md               # This file
```

---

## ⚡ Quick Start

### Prerequisites

- **Python 3.12+** (tested on 3.12, works on 3.14)
- **Windows** (commands below use `py` launcher; adapt for Linux/macOS)
- **GPU** (NVIDIA T4 or better) **required for training only** (Colab free tier works)
- **CPU** is sufficient for embedding generation, indexing, search, and the Gradio app

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/krishnaPm2040/E-Commerce-Multimodel-Product-Search.git
cd E-Commerce-Multimodel-Product-Search

# 2. Create and activate virtual environment
py -3.12 -m venv .venv
.venv\Scripts\activate.bat

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset from Kaggle
#    Place styles.csv and images/ folder into data/
#    https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

# 5. Run the data preparation notebooks (or scripts)
jupyter notebook notebooks/01_load.ipynb
jupyter notebook notebooks/04_split.ipynb
```

### Run Tests (CPU only)

```bash
pytest -q
# 157 passed
```

### Run the Gradio App (Day 6 — CPU only)

```bash
python -m app.app
```

The app launches at `http://localhost:7860` with:
- **Text search** — enter queries like "black men casual watches for winter"
- **Image search** — drag & drop a photo to find similar products
- **Model selector** — Pretrained / Fine-tuned / Fine-tuned + filters
- **Filter sidebar** — gender, category, colour dropdowns
- **Results grid** — top 12 products (4 per row) with match score, color chips, similarity buttons
- **Click any product** → enlarged view + multicolor variants below

---

## 🖥️ GPU Usage Summary

| Stage | Hardware | Notes |
|-------|----------|-------|
| Full-catalogue image embedding generation (pretrained CLIP) | **GPU strongly recommended** (T4: ~2.5 min) / CPU: 1–2 hrs | `embeddings/base.npy` ~91 MB |
| CLIP fine-tuning (Day 4) | **GPU REQUIRED** (Colab T4: ~15 min/epoch) | 3 epochs ~45 min |
| Fine-tuned catalogue re-embedding | **GPU strongly recommended** (T4: ~5 min) | Re-embeds all 44k images → `embeddings/ft.npy` |
| FAISS vector search (index build + query) | CPU | Index search: ~22 ms median (k=10) |
| Query parsing & metadata filtering | CPU | Rule-based / keyword matching |
| Gradio UI (app) | CPU | Runs entirely on CPU |
| Online CLIP query encoding (text/image) | CPU supported; GPU optional for speed | Embedding single query |
| Docker build & deployment | CPU | No GPU in container |
| Tests, linting, compilation, documentation | CPU | `pytest`, `ruff`, `compileall` |

> **Key point:** Only fine-tuning (Day 4) and large-scale embedding generation require a GPU. All retrieval, filtering, search, and the Gradio app run on CPU. The deployed application uses **CPU only** unless the deployment configuration explicitly provisions a GPU.

---

## 📋 Execution Plan (Day 1–Day 6)

### Day 1: Data & EDA ✅ **Complete**

| ID | Task | Deliverable | Notebook / Script |
|----|------|-------------|-------------------|
| M1.1 | Set up repo and environment | Repo with structure + README stub | — |
| M1.2 | Load the dataset | `data/styles_clean.csv` (44,441 products) | `notebooks/01_load.ipynb`, `src/data.py` |
| M1.3 | Exploratory analysis | EDA charts + 8 findings | `notebooks/02_eda.ipynb`, `src/eda.py` |
| M1.4 | Build captions | `data/captions.csv` (5,201 distinct) | `notebooks/03_captions.ipynb`, `src/captions.py` |
| M1.5 | Train/test split | `data/split.json` (80/10/10, seed=42) | `notebooks/04_split.ipynb`, `src/split.py` |

**Key outputs:** `data/styles_clean.csv`, `data/captions.csv`, `data/split.json`, `results/eda/`, `results/data_report.json`

**EDA Findings (from `results/eda/`):**
1. Gender skew: Men 49.86%, Women 41.93%, Unisex 4.87%, Boys 1.87%, Girls 1.47%
2. Top 3 main categories: Apparel 48.14%, Accessories 25.4%, Footwear 20.8%
3. Article types very uneven: top 5 (Tshirts, Shirts, Casual Shoes, Watches, Sports Shoes) = 39.8%
4. 35 of 142 article types have <10 products; 6 have exactly 1
5. Colour concentrated: Black 21.9%, top 5 = 59.5%
6. Season/usage skew: Summer 48.3%, Casual 78.0%
7. Missing labels: baseColour 15, season 21, usage 317, product name 7, year 1
8. Images are tiny: 60×80 pixels

---

### Day 2: Baseline — Pretrained CLIP ✅ **Complete**

| ID | Task | Deliverable | Notebook / Script |
|----|------|-------------|-------------------|
| M2.1 | Embed all images with CLIP ViT-B/32 | `embeddings/base.npy` (44,441 × 512) | `notebooks/05_embed_base.ipynb`, `src/embed.py` |
| M2.2 | Build FAISS IndexFlatIP | `src/index.py` with `ProductIndex` class | `notebooks/06_search_demo.ipynb`, `src/index.py` |
| M2.3 | Define metrics (Recall@5/10, MRR, nDCG@10) | `src/metrics.py` + unit tests | `src/metrics.py`, `tests/test_metrics.py` |
| M2.4 | Auto test set from captions | `results/baseline_auto.json` | `notebooks/07_baseline_auto.ipynb`, `src/evaluate.py` |
| M2.5 | Record baseline results | Results tab in Excel filled | `src/record_results.py` |

**Outputs:** `embeddings/base.npy`, `embeddings/base_ids.npy`, `results/baseline_auto.json`, `results/embed_base_run.json`

---

### Day 3: Realistic Test Sets ✅ **Complete**

| ID | Task | Deliverable | Notebook / Script |
|----|------|-------------|-------------------|
| M3.1 | Write 100 human search phrases | `data/test_human.csv` | `notebooks/08_baseline_human_image.ipynb`, `src/testsets.py` |
| M3.2 | Label correct results per query | Labels in same file (attribute rules) | `src/testsets.py` |
| M3.3 | Create 50 image query set | `data/test_image.csv` | `src/testsets.py` |
| M3.4 | Re-score baseline on human/image sets | `results/baseline_human.json`, `results/baseline_image.json` | `notebooks/08_baseline_human_image.ipynb` |

**Outputs:** `data/test_human.csv`, `data/test_image.csv`, `results/baseline_human.json`, `results/baseline_image.json`

---

### Day 4: Fine-tune CLIP (GPU Required) ✅ **Complete**

| ID | Task | Deliverable | Notebook / Script |
|----|------|-------------|-------------------|
| M4.1 | Training loop check (1 epoch, T4) | `models/runs/epoch1/` (log, checkpoint) | `notebooks/09_train_clip.ipynb`, `src/train_clip.py` |
| M4.2 | Tracked 3-epoch run with W&B/MLflow | `models/runs/lr1e-5/` (best.pt, train_log.json) | `notebooks/10_train_track.ipynb`, `src/finetune.py`, `src/val_recall.py`, `src/tracking.py` |
| M4.3 | Compare settings, choose on validation | `notes/finetune.md`, `models/clip-fashion/best.pt` | `notebooks/11_compare_settings.ipynb`, `src/finetune.py` |
| M4.4 | Evaluate best model on all test sets | `results/ft_*.json`, `embeddings/ft.npy` | `notebooks/12_evaluate_finetuned.ipynb`, `src/ft_eval.py`, `src/embed.py` |

**Outputs:** `models/clip-fashion/best.pt`, `models/clip-fashion/model_info.json`, `embeddings/ft.npy`, `embeddings/ft_ids.npy`, `results/ft_auto.json`, `results/ft_human.json`, `results/ft_image.json`, `notes/finetune.md`

**Fine-tuning details:**
- Model: CLIP ViT-B/32 (open_clip, openai weights)
- Learning rate: 1e-5 (chosen over 1e-6 and freeze-text)
- Epochs: 3 (early stopping on validation Recall@10)
- Batch size: 128, weight decay: 0.1, warmup: 10%
- Selection metric: Validation Recall@10 (hit rule: `attribute`)
- Device: Google Colab T4 (free tier)

---

### Day 5: Query Understanding & Hybrid Search ✅ **Complete**

| ID | Task | Deliverable | Notebook / Script |
|----|------|-------------|-------------------|
| M5.1 | Attribute extraction from queries | `src/query_parse.py` (gender, colour, category, season, usage) | `notebooks/13_Query understanding.ipynb`, `src/query_parse.py` |
| M5.2 | Hybrid ranking (filter/boost by parsed attributes) | `src/search.py` with fallback (never zero results) | `src/search.py` |
| M5.3 | Compare all setups on all test sets | Results tab + chart (same queries, same metrics) | `notebooks/13_Query understanding.ipynb` |
| M5.4 | Error analysis (20 failures) | `notes/errors.md`, `notes/errors_detail.json` | `notes/errors.md` |

**What Day 5 Implements:**

#### Query Parser (`src/query_parse.py`)
Rule-based keyword matching against known vocabularies extracted from the dataset:
- **Gender:** men, women, boys, girls, unisex
- **Colour:** 60+ colours (black, blue, white, red, green, navy, maroon, beige, olive, cream, gold, silver, turquoise, lavender, magenta, mauve, lime, peach, rust, teal, violet, burgundy, khaki, tan, copper, coral, fuchsia, indigo, ivory, mustard, pearl, plum, scarlet, azure, bronze, charcoal, emerald, mint, peacock, rose, sapphire, umber, vermilion, wine)
- **Season:** summer, winter, spring, fall/autumn
- **Usage:** casual, formal, sports, party, travel, work, home
- **ArticleType:** 142 types from dataset (tshirts, shirts, watches, jeans, dress, jacket, shoes, handbag, etc.)

Returns a `ParsedQuery` dataclass with `.filters()` method producing dict for search.

#### Hybrid Search (`src/search.py`)
- **Strict filters** (UI dropdowns): never relaxed — if empty, returns "No products match"
- **Parsed filters** (from query text): relaxed one-at-a-time in order: `season → usage → baseColour → gender → articleType` until ≥1 match (never returns zero)
- **Pool size:** 500 candidates from FAISS before filtering
- **Fill to k:** Top-k from filtered ranking; if insufficient, top up from larger unfiltered pool
- **Result flags:** `in_filters=True` for matched, `False` for "Outside filters" filler
- **Legacy API:** `HybridSearcher` class preserved for Day 5 evaluation scripts

#### Comparison (M5.3)
Three systems evaluated on identical test sets (auto, human, image) with identical metrics:
1. **Pretrained CLIP** — baseline
2. **Fine-tuned CLIP** — lr1e-5 checkpoint
3. **Fine-tuned CLIP + filters** — hybrid search with parsed attributes

#### Error Analysis (M5.4)
20 failure cases documented in `notes/errors.md` with `notes/errors_detail.json`:
- **Top 3 causes:** Colour confusion (similar hues), Rare categories (<10 samples), Vague queries (underspecified)
- Each case includes query, expected vs returned product images, parsed attributes, failure reason

> **No GPU required for Day 5.** Query parsing, FAISS retrieval, filtering, reranking, metric calculation, and error analysis run on CPU when embeddings already exist.

---

### Day 6: Application & Deployment ✅ **Complete**

| ID | Task | Deliverable | Script |
|----|------|-------------|--------|
| M6.1 | Gradio app (text + image search) | `app/app.py` — top 12 products as grid with name + attributes | `app/app.py` |
| M6.2 | Filters in UI (gender / category / colour) | Dropdowns + parsed attribute display | `app/app.py`, `app/theme.py` |
| M6.3 | Model comparison in UI | Pretrained / Fine-tuned / Fine-tuned + filters selector | `app/app.py`, `src/search.py` |
| M6.4 | Deployment preparation | Dockerfile, docker-compose.yml, DOCKER_README.md | `Dockerfile`, `docker-compose.yml` |

**What Day 6 Implements (`app/app.py` + `app/theme.py`):**

#### Gradio Application Features
- **Dual search modes:**
  - **Text tab:** Query box with 6 example chips, search button
  - **Image tab:** Drag-drop upload, camera capture support, search button
- **Model selector** (radio): `Pretrained` | `Fine-tuned` | `Fine-tuned + filters`
- **Filter sidebar** (always visible):
  - Gender: checkbox group (Men, Women, Boys, Girls, Unisex)
  - Category: dropdown (142 articleType values)
  - Colour: dropdown (60+ baseColour values)
- **Parsed attribute chips** displayed above results (from query parser)
- **Results grid:** 12 products, 4 per row, horizontal layout
  - Product image (3:4 aspect, padded, hover zoom)
  - Product name + attributes (category, colour, gender, season, usage)
  - Match score bar (cosine similarity)
  - Colour chips (applied / shown / dropped legend)
  - Similarity button (find similar products)
- **Click product** → enlarged view + horizontal multicolor variant swatches (6 preset colours)
- **Performance comparison panel:** Side-by-side metrics for all 3 model modes

#### Custom Theme (`app/theme.py`)
- **Palette:** Premium plum (`#3B1F4A`, `#55306A`) + coral (`#FF5A4E`)
- **Typography:** Instrument Sans (UI) + Instrument Serif (headlines)
- **Dark background:** `#171419` with `#211B24` panels
- **Responsive:** Breakpoints at 900px and 600px
- **No footer**, max-width 1500px centered container

#### Search Integration (`src/search.py` → `app/app.py`)
```python
# At startup (app/app.py):
register_engine("pretrained", True, pretrained_index, pretrained_metadata)
register_engine("finetuned", True, finetuned_index, finetuned_metadata)

# Per search (app/app.py → search()):
result = search(
    text=query,           # or image=uploaded_image
    filters=ui_filters,   # gender/category/colour from dropdowns
    model=model_key,      # "pretrained" or "finetuned"
    use_parsed_filters=(mode == "Fine-tuned + filters"),
    k=12
)
```


> **Deployment uses CPU only.** The Gradio app, FAISS search, query parsing, and CLIP query encoding all run on CPU. No GPU is provisioned for the deployed application unless explicitly configured.

---

## 📈 Evaluation Results & Comparison

Results recorded in `Multimodal_Product_Search.xlsx` (Results tab) and JSON files in `results/`.

### Pretrained CLIP (Baseline)

| Test Set | Recall@5 | Recall@10 | MRR | nDCG@10 | N Queries |
|----------|----------|-----------|-----|---------|-----------|
| **Auto (captions)** | 0.553 | 0.703 | 0.343 | 0.218 | 4,445 |
| **Human (100 queries)** | 0.890 | 0.920 | 0.715 | 0.547 | 100 |
| **Image (50 queries)** | 0.780 | 0.840 | 0.524 | 0.270 | 50 |

**Human set by difficulty:**
- Easy (35): R@5=0.886, R@10=0.914, MRR=0.698
- Medium (35): R@5=0.857, R@10=0.886, MRR=0.722
- Hard (30): R@5=0.933, R@10=0.967, MRR=0.726

### Fine-tuned CLIP (lr1e-5, selected on validation Recall@10)

| Test Set | Recall@5 | Recall@10 | MRR | nDCG@10 | N Queries |
|----------|----------|-----------|-----|---------|-----------|
| **Auto (captions)** | 0.883 | 0.933 | 0.740 | 0.618 | 4,445 |
| **Human (100 queries)** | 0.970 | 0.970 | 0.881 | 0.784 | 100 |
| **Image (50 queries)** | 0.780 | 0.880 | 0.649 | 0.422 | 50 |

**Human set by difficulty:**
- Easy (35): R@5=0.971, R@10=0.971, MRR=0.890
- Medium (35): R@5=1.000, R@10=1.000, MRR=0.883
- Hard (30): R@5=0.933, R@10=0.933, MRR=0.867

### Fine-tuned CLIP + Filters (Hybrid Search)
*Evaluated in Day 5 comparison notebook; results recorded in Excel Results tab.*

### Gains (Fine-tuned vs Pretrained, `attribute` rule)

| Test Set | Δ Recall@5 | Δ Recall@10 | Δ MRR | Δ nDCG@10 |
|----------|------------|-------------|-------|-----------|
| **Auto** | **+0.331** | **+0.230** | **+0.396** | **+0.400** |
| **Human** | **+0.080** | **+0.050** | **+0.166** | **+0.237** |
| **Image** | **0.000** | **+0.040** | **+0.125** | **+0.152** |

> Fine-tuning dramatically improves auto-caption retrieval (+33% Recall@5) and human queries (+8% Recall@5). Image queries show modest gains. Hybrid search with filters further improves precision on attribute-specific queries.

---

## 🔄 Architecture Flowchart

```mermaid
flowchart TD
    S([Start]) --> A1

    subgraph L1["Day 1: Data"]
        direction LR
        A1["Download Kaggle<br>fashion dataset"] --> A2["Load and clean data"]
        A2 --> D1{"Every product has<br>photo and labels?"}
        D1 -- No --> A3["Drop or repair row"]
        A3 --> A2
        D1 -- Yes --> A4["Build captions<br>from labels"]
        A4 --> A5["Split train val test<br>80 / 10 / 10"]
    end

    subgraph L2["Day 2-3: Baseline CLIP"]
        direction LR
        B1["Embed all photos<br>with CLIP"] --> B2["Build FAISS index"]
        B2 --> B3["Score on test sets"]
    end

    subgraph L3["Day 4: Fine-tuning GPU"]
        direction LR
        C1["Train CLIP on<br>train split"] --> D2{"Validation Recall@10<br>improved?"}
        D2 -- No --> C2["Lower learning rate<br>or freeze text encoder"]
        C2 --> C1
        D2 -- Yes --> C3["Re-embed photos with<br>fine-tuned model"]
        C3 --> C4["Score all test sets<br>once"]
    end

    subgraph L4["Day 5: Query Understanding"]
        direction LR
        E1["Parse queries"] --> E2["Extract attributes"]
        E2 --> E3["Hybrid search<br>CLIP + filters"]
    end

    subgraph L5["Day 6: App & Deploy"]
        direction LR
        F1["Gradio app"] --> F2["Filters in UI"]
        F2 --> F3["Push to HF Hub"]
        F3 --> F4["Deploy to Spaces"]
    end

    subgraph L6["Day 7: Docs & Demo"]
        direction LR
        G1["Results section"] --> G2["Charts + charts"]
        G2 --> G3["Limitations"]
        G3 --> G4["Demo video"]
        G4 --> G5["Final review"]
    end

    A5 --> B1
    B3 --> C1
    C4 --> E1
    E3 --> F1
    F4 --> G1

    classDef term fill:#1aa6a0,stroke:#0f7d78,color:#ffffff
    classDef step fill:#1f78d1,stroke:#14589c,color:#ffffff
    classDef decision fill:#f2a65a,stroke:#c77d2e,color:#1b1b1b
    class S,Z term
    class A1,A2,A3,A4,A5,B1,B2,B3,C1,C2,C3,C4,E1,E2,E3,F1,F2,F3,F4,G1,G2,G3,G4,G5 step
    class D1,D2,D3 decision
```

> **Note:** This flowchart is preserved from the original project documentation. Day 7 nodes are shown for completeness but this README covers Day 1–Day 6 only.

---

## 📦 Important Output Files

| File / Folder | Created By | Purpose |
|---------------|------------|---------|
| `data/styles_clean.csv` | Day 1 (01_load.ipynb) | Cleaned product metadata (44,441 rows) |
| `data/captions.csv` | Day 1 (03_captions.ipynb) | Text captions from labels (5,201 distinct) |
| `data/split.json` | Day 1 (04_split.ipynb) | Fixed train/val/test split (seed=42) |
| `data/test_human.csv` | Day 3 (testsets.py) | 100 human queries with attribute labels |
| `data/test_image.csv` | Day 3 (testsets.py) | 50 image query references |
| `embeddings/base.npy` | Day 2 (05_embed_base.ipynb) | Pretrained CLIP vectors (44,441 × 512) |
| `embeddings/base_ids.npy` | Day 2 | Product ID mapping for base embeddings |
| `embeddings/ft.npy` | Day 4 (12_evaluate_finetuned.ipynb) | Fine-tuned CLIP vectors |
| `embeddings/ft_ids.npy` | Day 4 | Product ID mapping for fine-tuned embeddings |
| `results/baseline_auto.json` | Day 2 (07_baseline_auto.ipynb) | Pretrained scores on auto test set |
| `results/baseline_human.json` | Day 3 (08_baseline_human_image.ipynb) | Pretrained scores on human test set |
| `results/baseline_image.json` | Day 3 | Pretrained scores on image test set |
| `results/ft_auto.json` | Day 4 (12_evaluate_finetuned.ipynb) | Fine-tuned scores on auto test set |
| `results/ft_human.json` | Day 4 | Fine-tuned scores on human test set |
| `results/ft_image.json` | Day 4 | Fine-tuned scores on image test set |
| `models/clip-fashion/best.pt` | Day 4 (11_compare_settings.ipynb) | **Best fine-tuned model checkpoint** |
| `models/clip-fashion/model_info.json` | Day 4 | Validation-only selection proof |
| `notes/finetune.md` | Day 4 (11_compare_settings.ipynb) | Fine-tuning comparison notes |
| `src/query_parse.py` | Day 5 (13_Query understanding.ipynb) | Query → attribute extraction |
| `src/search.py` | Day 5 + Day 6 | Hybrid search with filters + fallback |
| `notes/errors.md` | Day 5 (13_Query understanding.ipynb) | Error analysis (top 3 causes) |
| `notes/errors_detail.json` | Day 5 | 20 failure cases with details |
| `app/app.py` | Day 6 | Gradio application |
| `app/theme.py` | Day 6 | Custom plum/coral theme |

---



## 🔗 References

| Resource | Link | Purpose |
|----------|------|---------|
| Kaggle Dataset | https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small | ~44k images + attributes |
| OpenCLIP | https://github.com/mlfoundations/open_clip | CLIP models + fine-tuning |
| FAISS | https://github.com/facebookresearch/faiss | Vector search index |
| Gradio | https://www.gradio.app | Web app with image upload |
| Google Colab | https://colab.research.google.com | Free T4 GPU for training |
| Hugging Face Hub | https://huggingface.co | Publish models, free demo hosting |
| MLflow / W&B | https://mlflow.org / https://wandb.ai | Track training runs |

---

*E-commerce Multimodal Product Search — Day 1–Day 6 complete. Last updated: 2026-12-18*