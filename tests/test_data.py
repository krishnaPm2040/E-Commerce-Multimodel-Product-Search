"""Tests for src/data.py. Run with: pytest -q   (no GPU, no real dataset needed)"""
from PIL import Image

from src.data import clean_styles, is_image_ok, read_styles

HEADER = "id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName\n"


def make_csv(tmp_path, lines):
    p = tmp_path / "styles.csv"
    p.write_text(HEADER + "".join(lines), encoding="utf-8")
    return p


def make_image(path):
    Image.new("RGB", (4, 4), "red").save(path)


def test_comma_in_name_is_fixed_not_dropped(tmp_path):
    p = make_csv(tmp_path, [
        "1,Men,Apparel,Topwear,Shirts,Blue,Summer,2012,Casual,Plain Shirt\n",
        "2,Men,Personal Care,Fragrance,Perfume,Blue,Spring,2017,Casual,Boss Perfume, Gel Set\n",
    ])
    df, n_fixed = read_styles(p)
    assert len(df) == 2
    assert n_fixed == 1
    assert df.loc[df.id == 2, "productDisplayName"].item() == "Boss Perfume, Gel Set"


def test_broken_and_empty_files_are_not_ok(tmp_path):
    good, bad, empty = tmp_path / "g.jpg", tmp_path / "b.jpg", tmp_path / "e.jpg"
    make_image(good)
    bad.write_bytes(b"not an image")
    empty.write_bytes(b"")
    assert is_image_ok(good)
    assert not is_image_ok(bad)
    assert not is_image_ok(empty)
    assert not is_image_ok(tmp_path / "missing.jpg")


def test_clean_styles_drops_missing_broken_and_duplicates(tmp_path):
    img = tmp_path / "images"
    img.mkdir()
    make_image(img / "1.jpg")
    (img / "3.jpg").write_bytes(b"broken")      # 2.jpg is missing
    p = make_csv(tmp_path, [
        "1,Men,Apparel,Topwear,Shirts,Blue,Summer,2012,Casual,A\n",
        "1,Men,Apparel,Topwear,Shirts,Blue,Summer,2012,Casual,A\n",   # duplicate
        "2,Women,Apparel,Topwear,Tops,Red,Summer,2012,Casual,B\n",
        "3,Women,Apparel,Topwear,Tops,Red,Summer,2012,Casual,C\n",
    ])
    df, report = clean_styles(p, img, show_progress=False)
    assert df["id"].tolist() == [1]
    assert report["duplicates_dropped"] == 1
    assert report["missing_image_ids"] == [2]
    assert report["broken_image_ids"] == [3]
    assert report["clean_products"] == 1