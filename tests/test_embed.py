"""Tests for src/embed.py. A fake encoder is used, so no torch / CLIP download is needed."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.embed import (check_embeddings, embed_images, l2_normalize, load_embeddings,
                       product_ids, save_embeddings)


def fake_encode(images):
    """Fake 'model': column 0 = the image's red value (we paint red = product id), column 1 = 1."""
    return np.array([[np.asarray(im)[0, 0, 0], 1.0, 0.5, 0.25] for im in images], dtype=np.float32)


@pytest.fixture
def images_dir(tmp_path):
    ids = [3, 10, 25, 7, 40, 18, 99]
    for i in ids:
        Image.new("RGB", (6, 8), (i, 0, 0)).save(tmp_path / f"{i}.jpg", quality=100)
    return tmp_path, np.array(sorted(ids))


def test_l2_normalize_gives_unit_length_and_survives_zero_vector():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.isfinite(out).all()


def test_one_vector_per_product_and_normalised(images_dir):
    d, ids = images_dir
    emb = embed_images(ids, fake_encode, d, batch_size=3, show_progress=False)
    assert emb.shape == (len(ids), 4)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5)
    assert check_embeddings(emb, ids, ids)


def test_row_i_belongs_to_product_i(images_dir):
    d, ids = images_dir
    emb = embed_images(ids, fake_encode, d, batch_size=2, show_progress=False)
    recovered = emb[:, 0] / emb[:, 1]          # = red value = product id (jpeg is lossy: +-2)
    assert np.allclose(recovered, ids, atol=2)


def test_batch_size_does_not_change_result(images_dir):
    d, ids = images_dir
    a = embed_images(ids, fake_encode, d, batch_size=1, show_progress=False)
    b = embed_images(ids, fake_encode, d, batch_size=100, show_progress=False)
    assert np.allclose(a, b)


def test_missing_image_gives_clear_error(images_dir):
    d, ids = images_dir
    with pytest.raises(FileNotFoundError, match="12345"):
        embed_images(np.append(ids, 12345), fake_encode, d, show_progress=False)


def test_grayscale_image_is_converted(tmp_path):
    Image.new("L", (6, 8), 50).save(tmp_path / "5.jpg")
    emb = embed_images(np.array([5]), fake_encode, tmp_path, show_progress=False)
    assert emb.shape == (1, 4)


def test_check_catches_problems():
    ids = np.array([1, 2, 3])
    good = l2_normalize(np.random.default_rng(0).normal(size=(3, 8)))
    assert check_embeddings(good, ids, ids, dim=8)
    with pytest.raises(ValueError):
        check_embeddings(good[:2], ids[:2], ids)                  # a product is missing
    with pytest.raises(ValueError):
        check_embeddings(good, ids[::-1], ids)                    # wrong order
    with pytest.raises(ValueError):
        check_embeddings(good * 2, ids, ids)                      # not normalised
    bad = good.copy(); bad[1, 0] = np.nan
    with pytest.raises(ValueError):
        check_embeddings(bad, ids, ids)                           # NaN
    with pytest.raises(ValueError):
        check_embeddings(good, ids, ids, dim=512)                 # wrong dimension


def test_product_ids_sorted_and_duplicates_rejected(tmp_path):
    pd.DataFrame({"id": [5, 1, 3], "caption": "x"}).to_csv(tmp_path / "c.csv", index=False)
    assert list(product_ids(tmp_path / "c.csv")) == [1, 3, 5]
    pd.DataFrame({"id": [1, 1], "caption": "x"}).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError):
        product_ids(tmp_path / "d.csv")


def test_save_and_load_round_trip(tmp_path):
    ids = np.array([4, 8, 15])
    emb = l2_normalize(np.random.default_rng(1).normal(size=(3, 8)))
    save_embeddings(emb, ids, tmp_path / "e" / "base.npy", tmp_path / "e" / "base_ids.npy")
    emb2, ids2 = load_embeddings(tmp_path / "e" / "base.npy", tmp_path / "e" / "base_ids.npy")
    assert np.array_equal(emb, emb2) and np.array_equal(ids, ids2)
    assert emb2.dtype == np.float32
