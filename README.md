# E-commerce Multimodal Product Search (Text + Image)

## Setup (Windows, Python 3.12)

```
py -3.12.10 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pytest -q
```

Project folders:

```
data/            dataset (not in git)
notebooks/       notebooks that call src/
src/             code (config.py = all settings)
tests/           pytest tests
results/         saved numbers
app/             Gradio app
requirements.txt pandas pillow tqdm scikit-learn matplotlib pytest ipykernel
```

## How it works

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

## Load and clean the data

Dataset: Kaggle [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small).
Put `styles.csv` and `images/` inside `data/`.

Run `notebooks/01_load.ipynb` (code in `src/data.py`).
Numbers from `results/data_report.json`:

| Step | Count |
|---|---|
| Rows in styles.csv | 44,446 |
| Names with a comma, repaired (not dropped) | 22 |
| Duplicate ids dropped | 0 |
| Missing images dropped | 5 |
| Broken images dropped | 0 |
| **Clean products** | **44,441** |

Output: `data/styles_clean.csv`


### Exploratory analysis

Charts are in `results/eda/`. Findings, computed from `data/styles_clean.csv`:

1. **Gender is skewed.** Men 49.86%, Women 41.93%, Unisex 4.87%, Boys 1.87%, Girls 1.47%.
2. **Three main categories dominate.** Apparel 48.14%, Accessories 25.4%, Footwear 20.8%. The other four main categories together are under 6%.
3. **Article types are very uneven.** There are 142 article types. The top 5 (Tshirts, Shirts, Casual Shoes, Watches, Sports Shoes) are 39.8% of all products, and the top 10 are 57.3%.
4. **Many article types are rare.** 35 of the 142 have fewer than 10 products, and 6 have exactly one. Together the 35 hold only 154 products (0.3%).
5. **Colour is concentrated.** There are 46 base colours; Black alone is 21.9% and the top 5 are 59.5%.
6. **Season and usage are skewed.** Summer is 48.3% of products and Casual is 78.0% of usage values.
7. **A few labels are missing.** baseColour 15, season 21, usage 317, product name 7, year 1. Missing text labels become `"Unknown"` when metadata is loaded.
8. **Images are tiny.** The images checked are 60 x 80 pixels (see Limitations).

### Captions

`src/captions.py` builds one text caption per product from its labels, saved as `data/captions.csv` (44,441 rows, about 6.2 words each). Examples:

| Caption | Product name |
|---|---|
| black men casual watches for winter | CASIO ENTICER Men Black Dial Analogue Watch BS119 |
| blue men casual jeans for fall | Flying Machine Blue Jeans |
| white men sports shoes for summer | Nike Men Dart VII White Sports Shoes |

Captions come from labels only, so there are just **5,201 distinct captions** for 44,441 products: many products share the same caption.

### Train / validation / test split

`src/split.py` (run through `notebooks/04_split.ipynb`) writes `data/split.json`.

- Split **by product** (one row = one product), so no product is ever in two splits.
- **Stratified by `articleType`**, with seed **42**. The sizes are set in `src/config.py`.
- Article types with fewer than 10 products are pooled only to build the stratification key; their real labels are unchanged.

| Split | Products | Share |
|---|---|---|
| train | 35,552 | 80% |
| val | 4,444 | 10% |
| test | 4,445 | 10% |

Check (in `check_split` and the tests): no overlap between splits, and together they cover all 44,441 products. The largest category-share gap between train and test is 0.0003. The test split contains 119 of the 142 article types; very rare types cannot appear in every split.

**`data/split.json` is committed. Do not regenerate it after training starts.**

## Baseline: pretrained CLIP

### Image embeddings (M2.1)

`src/embed.py` + `notebooks/05_embed_base.ipynb`:

- Model: CLIP **ViT-B/32**, original OpenAI weights, loaded with `open_clip` (free, MIT licence).
- Every product image (all splits) becomes a **512-dimensional, L2-normalised** float32 vector.
- Saved to `embeddings/base.npy` (shape 44,441 x 512) and `embeddings/base_ids.npy` (the product id of each row). Row *i* of `base.npy` belongs to product `base_ids[i]`.
- Embeddings are **not in git** (about 91 MB). Regenerate them with notebook 05.

Run record (Colab T4): ~2 min 27 sec.

The heavy step is embedding all images, so use a GPU (a Colab T4 takes a few minutes; a laptop CPU takes roughly 1 to 2 hour).

Output: `embeddings/base.npy`, `embeddings/base_ids.npy`, `results/embed_base_run.json`

### FAISS search (M2.2)

`src/index.py` + `notebooks/06_search_demo.ipynb`. An exact inner-product index (`IndexFlatIP`) over the normalised vectors, so the score is cosine similarity (1.0 = identical).

```python
from src.embed import load_clip_models
from src.index import ProductIndex

encode_image, encode_text, device = load_clip_models()
pi = ProductIndex.from_files(encode_image, encode_text)

ids, scores = pi.search_text("red floral summer dress", k=10)      # text  -> image
ids, scores = pi.search_image(img, k=10, exclude_ids=[product_id])  # image -> image
```

When the query image is itself a catalogue product, pass `exclude_ids` so the product does not return itself. Search runs on CPU; no GPU is needed.

| Measurement (ms) | Median | 95th Percentile | Max |
|---|---|---|---|
| Index search only (k=10) | 21.7 | 37.7 | 52.9 |
| Text query, end to end | 137.7 | 174.9 | 259.6 |
| Image query, end to end | 204.0 | 366.8 | 443.3 |

`notebooks/06_search_demo.ipynb`.

### Retrieval metrics (M2.3)

`src/metrics.py` + `src/metadata.py` define how we score a search system.
+`notebooks/06_search_demo.ipynb` 

**Hit rules** (what counts as a correct result):

| Rule | Definition |
|---|---|
| `attribute` | Same `articleType`, `baseColour`, `gender` (full attribute match) |
| `attribute_core` | Same `articleType` and `baseColour` only |
| `exact_item` | Exact same product id |

**Metrics** (computed per query, then averaged):

| Metric | Meaning |
|---|---|
| Recall@5 | Fraction of queries where a correct product is in top 5 |
| Recall@10 | Fraction of queries where a correct product is in top 10 |
| MRR | Mean Reciprocal Rank of first correct product |
| nDCG@10 | Normalised Discounted Cumulative Gain at 10 |

Tests: `tests/test_metrics.py` (21 tests), `tests/test_metadata.py` (5 tests). All pass.

### Auto test set evaluation (M2.4)

`src/evaluate.py` + `notebooks/07_baseline_auto.ipynb`.

- Queries = captions of **test-split** products (4,445 queries).
- For each query, search the full catalogue (44,441 products).
- Score with all three hit rules.

Output: `results/baseline_auto.json` (scores per rule).

Example scores (pretrained CLIP, `attribute` rule):
- Recall@5: ~0.55
- Recall@10: ~0.68
- MRR: ~0.42
- nDCG@10: ~0.45

### Excel results recording (M2.5)

`src/record_results.py` copies saved JSON scores into the project Excel file.

```bash
python -m src.record_results --xlsx "Multimodal_Product_Search.xlsx" \
    --json results/baseline_auto.json --test-set auto
```

## Human & Image test sets (M3.1 – M3.4)

`src/testsets.py` + `notebooks/08_baseline_human_image.ipynb`.

| Test set | Size | Source | Labels |
|---|---|---|---|
| **Human** | 100 queries | Hand-written search phrases | `attribute` / `attribute_core` / `exact_item` per query |
| **Image** | 50 queries | Real product photos from test split | Same product = correct |

Both scored with the same metrics and hit rules as the auto set.

Outputs:
- `results/baseline_human.json` (includes `by_difficulty` breakdown: easy/medium/hard)
- `results/baseline_image.json`

These are the **pretrained baselines** — fine-tuned models must beat these.

## Fine-tuning CLIP (M4.1 – M4.4)

All fine-tuning runs on **Colab T4 GPU**. Local machine runs tests only (CPU).

### M4.1: Training loop check (`notebooks/09_train_clip.ipynb`)

Runs one real epoch on T4 to verify memory and speed.

```python
from src.train_clip import TrainConfig, train
record = train(TrainConfig(epochs=1, run_name="epoch1"))
```

Output: `models/runs/epoch1/` containing:
- `best.pt` — checkpoint with best validation loss (~577 MB)
- `last.pt` — last epoch checkpoint
- `train_log.json` — full run record (device, GPU memory, loss, steps, versions)

**Done when:** Runs without OOM on T4. Log shows `peak_gpu_gb` ~8.7, `pairs_per_second` ~200.

### M4.2: Tracked 4-epoch run (`notebooks/10_train_track.ipynb`)

Trains 4 epochs with validation Recall@10 logged every epoch. Uses W&B or MLflow for tracking.

```python
from src.finetune import run_experiments
records = run_experiments(settings={"lr1e-5": {"lr": 1e-5}}, epochs=4, tracker="wandb")
```

Output: `models/runs/lr1e-5/` containing:
- `best.pt` — checkpoint chosen by validation Recall@10 (SELECT_METRIC)
- `last.pt`
- `train_log.json` — full record with `history` (per-epoch metrics), `epoch0` (pretrained validation scores), `best_epoch`, `best_value`, `selected_by`

**Done when:** Validation Recall@10 improves over epochs.

**Download from Colab (last cell of notebook 10):**
- `clip-fashion.zip` → extract to `models/clip-fashion/`
- `lr1e-5/train_log.json` → `models/runs/lr1e-5/train_log.json`

### M4.3: Compare settings, choose on validation (`notebooks/11_compare_settings.ipynb`)

Compares multiple settings on the **validation split only** (test split never used).

Settings compared:
| Setting | Learning rate | Frozen encoder |
|---|---|---|
| `lr1e-5` | 1e-5 | none |
| `lr1e-6` | 1e-6 | none |
| `lr1e-5-freeze-text` | 1e-5 | text |

```python
from src.finetune import run_experiments, summarize_runs, choose_best, export_best, write_notes
records = run_experiments(epochs=4, tracker="wandb")
summary = summarize_runs(records)
best = choose_best(summary)
export_best(best, records[best])
write_notes(summary, best)
```

Outputs:
- `models/clip-fashion/best.pt` — chosen model checkpoint
- `models/clip-fashion/model_info.json` — proof of validation-only selection
- `notes/finetune.md` — comparison table + facts + your conclusions
- `models/runs/lr1e-6/train_log.json`, `models/runs/lr1e-5-freeze-text/train_log.json`

**Done when:** Best setting chosen on validation, notes written.

**Download from Colab (last cell of notebook 11):**
- `clip-fashion.zip` (updated) → replace `models/clip-fashion/`
- `finetune.md` → `notes/finetune.md`
- `lr1e-6/train_log.json`, `lr1e-5-freeze-text/train_log.json`

### M4.4: Evaluate fine-tuned model on test sets (`notebooks/12_evaluate_finetuned.ipynb`)

Scores the **chosen model** on all three test sets (auto, human, image) — **once**, after validation selection.

```python
from src.ft_eval import check_ready, embed_catalogue, score_test_sets, save_test_results
encode_image, encode_text, device, info = embed_catalogue()  # re-embeds all 44,441 photos
pi = ProductIndex.from_files(encode_image, encode_text, config.FT_EMB, config.FT_IDS)
results = score_test_sets(pi, meta)
save_test_results(results, info)
```

Outputs:
- `embeddings/ft.npy`, `embeddings/ft_ids.npy` — fine-tuned embeddings (~91 MB each)
- `results/ft_auto.json`, `ft_human.json`, `ft_image.json` — test scores
- `comparison_table()` — pretrained vs fine-tuned per test set & metric

**Done when:** All three `ft_*.json` exist with valid scores.

**Download from Colab (last cell of notebook 12):**
- `ft_auto.json`, `ft_human.json`, `ft_image.json` → `results/`
- `ft.npy`, `ft_ids.npy` → `embeddings/` (keep for Day 5, do not commit)

## Local verification (CPU only)

```bash
# Run all tests
pytest -q
# 157 passed

# Lint
ruff check src tests
# All checks passed

# Compile check
python -m compileall -q src tests
# exit 0
```

## Key output folders (what to check)

| Folder | Created by | Contains |
|---|---|---|
| `models/runs/epoch1/` | Notebook 09 | M4.1 evidence (T4 log, checkpoint) |
| `models/runs/lr1e-5/` | Notebook 10 | M4.2 tracked run |
| `models/runs/lr1e-6/` | Notebook 11 | M4.3 comparison run |
| `models/runs/lr1e-5-freeze-text/` | Notebook 11 | M4.3 comparison run |
| `models/clip-fashion/` | Notebook 11 | **Chosen model** (`best.pt` + `model_info.json`) |
| `notes/finetune.md` | Notebook 11 | M4.3 comparison notes |
| `embeddings/ft.npy`, `ft_ids.npy` | Notebook 12 | Fine-tuned embeddings |
| `results/ft_auto.json`, `ft_human.json`, `ft_image.json` | Notebook 12 | M4.4 test scores |

## Limitations & Known Issues

1. **QuickGELU vs GELU** — `open_clip` 4.2.2 builds ViT-B/32 with GELU; original OpenAI CLIP uses QuickGELU. This causes a small fidelity gap (cosine ~0.94–0.97 vs QuickGELU). Not fixed to avoid regenerating all embeddings/checkpoints.
2. **No local GPU** — Training requires Colab T4. Local tests use `tiny_clip` (CPU) and cached checkpoints.
3. **Raw `styles.csv` not in git** — Notebook 01 cannot be re-run from scratch without downloading from Kaggle.
4. **Python 3.14 locally** — README documents 3.12; `pyproject.toml` requires `>=3.12`. All tests pass on 3.14.

