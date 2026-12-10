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

# Metrics (M2.3)
RECALL_KS = (5, 10)             # Recall@5 and Recall@10
NDCG_K = 10                     # nDCG@10 (and MRR is measured over the top 10 too)

# Evaluation (M2.4)
TEST_AUTO_CSV = DATA_DIR / "test_auto.csv"      # test-split captions used as queries

# Test sets (Day 3)
TEST_HUMAN_CSV = DATA_DIR / "test_human.csv"    # 100 hand-written queries with labelled rules (M3.1, M3.2)
TEST_IMAGE_CSV = DATA_DIR / "test_image.csv"    # 50 test photos used as queries (M3.3)

WANDB_PROJECT = "fashion-clip-search"
# Fine-tuning outputs (M4.2 / M4.3)
HEADLINE_RULE = "attribute"          # "attribute" | "attribute_core" | "exact_item"
MODEL_DIR = MODELS_DIR / "clip-fashion"
NOTES_DIR = ROOT / "notes"

# Fine-tuning evaluation (M4.4)
FT_EMB = EMBED_DIR / "ft.npy"
FT_IDS = EMBED_DIR / "ft_ids.npy"
# Fine-tuning (M4.1)
TRAIN_LR = 1e-5                 # small: the pretrained weights are already good (range 1e-6 to 1e-5)
TRAIN_WEIGHT_DECAY = 0.1
TRAIN_BATCH = 128               # 64-128; every other image in the batch is a negative
TRAIN_EPOCHS = 3
TRAIN_WARMUP_FRAC = 0.1         # share of steps with a rising learning rate
MODELS_DIR = ROOT / "models"
RUNS_DIR = MODELS_DIR / "runs"   # one folder per training run (checkpoints are NOT committed)