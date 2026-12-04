# E-commerce Multimodal Product Search (Text + Image)

## Setup (Windows, Python 3.12)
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
py -3.12.10 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pytest -q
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

1. **Gender is skewed.** Men 49.86%, Women 41.93%, Unisex 4.87%, Boys 1.87%, Girls 1.87%.
2. **Three main categories dominate.** Apparel 48.14%, Accessories 25.4%, Footwear 20.8%. The other four
   main categories together are under 6%.
3. **Article types are very uneven.** There are 142 article types. The top 5 (Tshirts, Shirts, Casual Shoes,
   Watches, Sports Shoes) are 39.8% of all products, and the top 10 are 57.3%.
4. **Many article types are rare.** 35 of the 142 have fewer than 10 products, and 6 have exactly one.
   Together the 35 hold only 154 products (0.3%).
5. **Colour is concentrated.** There are 46 base colours; Black alone is 21.9% and the top 5 are 59.5%.
6. **Season and usage are skewed.** Summer is 48.3% of products and Casual is 78.0% of usage values.
7. **A few labels are missing.** baseColour 15, season 21, usage 317, product name 7, year 1.
   Missing text labels become `"Unknown"` when metadata is loaded.
8. **Images are tiny.** The images checked are 60 x 80 pixels (see Limitations).

### Captions 

`src/captions.py` builds one text caption per product from its labels, saved as `data/captions.csv`
(44,441 rows, about 6.2 words each). Examples (caption vs. product name):

| Caption | Product name |
|---|---|
| black men casual watches for winter | CASIO ENTICER Men Black Dial Analogue Watch BS119 |
| blue men casual jeans for fall | Flying Machine Blue Jeans |
| white men sports shoes for summer | Nike Men Dart VII White Sports Shoes |

Captions come from labels only, so there are just **5,201 distinct captions** for 44,441 products:
many products share the same caption.

### Train / validation / test split 

`src/split.py` (run through `notebooks/04_split.ipynb`) writes `data/split.json`.

- Split **by product** (one row = one product), so no product is ever in two splits.
- **Stratified by `articleType`**, with seed **42**. The sizes are set in `src/config.py`.
- Article types with fewer than 10 products are pooled only to build the stratification key; their real
  labels are unchanged.

| Split | Products | Share |
|---|---|---|
| train | 35,552 | 80% |
| val | 4,444 | 10% |
| test | 4,445 | 10% |

Check (in `check_split` and the tests): no overlap between splits, and together they cover all 44,441
products. The largest category-share gap between train and test is 0.0003. The test split contains
119 of the 142 article types; very rare types cannot appear in every split.

**`data/split.json` is committed. Do not regenerate it after training starts.**

## Baseline: pretrained CLIP

### Image embeddings 

`src/embed.py` + `notebooks/05_embed_base.ipynb`:

- Model: CLIP **ViT-B/32**, original OpenAI weights, loaded with `open_clip` (free, MIT licence).
- Every product image (all splits) becomes a **512-dimensional, L2-normalised** float32 vector.
- Saved to `embeddings/base.npy` (shape 44,441 x 512) and `embeddings/base_ids.npy` (the product id of each
  row). Row *i* of `base.npy` belongs to product `base_ids[i]`.
- Embeddings are **not in git** (about 91 MB). Regenerate them with notebook 05.

Run record: (e.g. Colab T4)_, time 02:27.

The heavy step is embedding all images, so use a GPU (a Colab T4 takes a few minutes; a laptop CPU takes
roughly 1 to 2 hour).

### FAISS search 

`src/index.py` + `notebooks/06_search_demo.ipynb`. An exact inner-product index (`IndexFlatIP`) over the
normalised vectors, so the score is cosine similarity (1.0 = identical).

```python
from src.embed import load_clip_models
from src.index import ProductIndex

encode_image, encode_text, device = load_clip_models()
pi = ProductIndex.from_files(encode_image, encode_text)

ids, scores = pi.search_text("red floral summer dress", k=10)      # text  -> image
ids, scores = pi.search_image(img, k=10, exclude_ids=[product_id])  # image -> image
```

When the query image is itself a catalogue product, pass `exclude_ids` so the product does not return itself.
Search runs on CPU; no GPU is needed.

| Measurement (ms) | Median | 95th percentile |
|---|---|---|
| Index search only (k=10) | {'median_ms': 20.5, 'p95_ms': 26.6, 'max_ms': 27.9}
| Text query, end to end | {'median_ms': 146.0, 'p95_ms': 210.1, 'max_ms': 302.1}
| Image query, end to end |  {'median_ms': 187.3, 'p95_ms': 271.5, 'max_ms': 361.4}

Fill in the table from the last cell of `notebooks/06_search_demo.ipynb`. Target: index search under 100 ms.




