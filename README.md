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
