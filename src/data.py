"""M1.2 - Load styles.csv and remove products with missing or broken images."""
import csv
import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


def read_styles(csv_path):
    """Read styles.csv into a DataFrame.

    Some product names contain a comma but are not quoted, so the row splits
    into too many columns. We join the extra pieces back into the last column
    (productDisplayName) instead of dropping the row.
    Returns (df, n_fixed).
    """
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_cols = len(header)
        year_at = header.index("year") if "year" in header else None
        rows, n_fixed = [], 0
        for r in reader:
            if not r:                                   # skip empty lines
                continue
            if len(r) > n_cols:                         # name was split by a comma
                r = r[: n_cols - 1] + [",".join(r[n_cols - 1 :])]
                n_fixed += 1
                # The repair is only valid if the extra comma was in the LAST column. If it was
                # earlier, every later field is shifted: fail loudly instead of keeping bad data.
                bad_id = not r[0].strip().isdigit()
                bad_year = year_at is not None and r[year_at].strip() not in ("",) and not r[year_at].strip().isdigit()
                if bad_id or bad_year:
                    raise ValueError(f"cannot repair row {r[:3]}...: the extra comma is not in the last "
                                     f"column ({header[-1]}), so the other fields are shifted")
            rows.append(r)

    df = pd.DataFrame(rows, columns=header)
    df = df.replace("", pd.NA)                          # empty text -> missing value
    df["id"] = df["id"].astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return df, n_fixed


def image_path(images_dir, product_id):
    """Path of the image for one product: images/<id>.jpg."""
    return Path(images_dir) / f"{product_id}.jpg"


def is_image_ok(path):
    """True if the file exists, is not empty, and opens fully as an image."""
    try:
        if os.path.getsize(path) == 0:
            return False
        with Image.open(path) as im:
            im.verify()                                 # checks the file header
        with Image.open(path) as im:
            im.load()                                   # reads all pixels (catches cut-off files)
        return True
    except (OSError, SyntaxError, Image.DecompressionBombError):
        # OSError: missing, unreadable, truncated or not an image (includes UnidentifiedImageError)
        # SyntaxError: corrupt PNG chunks raised by verify(); DecompressionBombError: absurd pixel count
        return False


def clean_styles(csv_path, images_dir, show_progress=True):
    """Full M1.2 cleaning. Returns (clean_df, report_dict)."""
    df, n_fixed = read_styles(csv_path)
    report = {"rows_in_file": len(df), "names_fixed": n_fixed}

    # 1. duplicate ids
    before = len(df)
    df = df.drop_duplicates(subset="id")
    report["duplicates_dropped"] = before - len(df)

    # 2. missing image files
    paths = [image_path(images_dir, i) for i in df["id"]]
    exists = [p.exists() for p in paths]
    missing_ids = df.loc[[not e for e in exists], "id"].tolist()
    df = df[exists]
    report["missing_images"] = len(missing_ids)
    report["missing_image_ids"] = missing_ids

    # 3. broken image files
    ok = [is_image_ok(image_path(images_dir, i))
          for i in tqdm(df["id"], desc="checking images", disable=not show_progress)]
    broken_ids = df.loc[[not o for o in ok], "id"].tolist()
    df = df[ok]
    report["broken_images"] = len(broken_ids)
    report["broken_image_ids"] = broken_ids

    report["clean_products"] = len(df)
    return df.reset_index(drop=True), report


def save_clean(df, report, clean_csv, report_json):
    """Save the clean table and the cleaning report (numbers for the README)."""
    Path(report_json).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_csv, index=False)
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)