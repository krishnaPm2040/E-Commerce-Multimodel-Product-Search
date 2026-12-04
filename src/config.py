"""All project settings in one place (rule 7). Import from here; never hard-code paths."""
from pathlib import Path

# Project root = the folder that contains src/
ROOT = Path(__file__).resolve().parent.parent

# Paths (Day 1)
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
STYLES_CSV = DATA_DIR / "styles.csv"
CLEAN_CSV = DATA_DIR / "styles_clean.csv"
CAPTIONS_CSV = DATA_DIR / "captions.csv"
SPLIT_JSON = DATA_DIR / "split.json"
EMBED_DIR = ROOT / "embeddings"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Reproducibility (rule 11)
SEED = 42

# Split sizes (M1.5)
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
TEST_FRAC = 0.1

STRAT_COL = "articleType"   # category used to stratify the split
MIN_STRATUM = 10            # categories with fewer products are pooled for stratifying

# Embeddings (M2.1)
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"      # original OpenAI weights = the 'pretrained CLIP' baseline
EMBED_BATCH = 128               # lower to 64 if you run out of memory
BASE_EMB = EMBED_DIR / "base.npy"         # (n_products, 512) normalised vectors
BASE_IDS = EMBED_DIR / "base_ids.npy"     # product id of each row of base.npy

# Search (M2.2)
TOP_K = 10                      # results returned per query