"""The benchmark's metric and its guards against a flattering number."""

import numpy as np
import pytest
from PIL import Image

from scripts import benchmark as b


def brute_auc(real, fake):
    return np.mean([(f > r) + 0.5 * (f == r) for f in fake for r in real])


def test_auc_matches_the_definition_including_ties():
    rng = np.random.default_rng(0)
    real, fake = rng.integers(0, 8, 60) / 8, rng.integers(2, 10, 45) / 8
    assert b.auc(real, fake) == pytest.approx(brute_auc(real, fake))
    assert b.auc(np.zeros(5), np.ones(5)) == 1.0
    assert b.auc(np.ones(5), np.zeros(5)) == 0.0
    assert b.auc(np.ones(5), np.ones(5)) == 0.5


def test_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    est, lo, hi = b.auc_ci(rng.normal(0, 1, 200), rng.normal(1, 1, 200), n=200)
    assert lo < est < hi


@pytest.mark.parametrize("how", ["crop", "resize"])
@pytest.mark.parametrize("size", [(270, 270), (640, 427), (1024, 1024), (256, 300)])
def test_every_image_ends_up_the_same_size(how, size):
    assert b.normalise(Image.new("RGB", size), how).size == (b.SIZE, b.SIZE)


def test_crop_never_resamples_pixels():
    a = np.random.default_rng(2).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    out = np.asarray(b.normalise(Image.fromarray(a), "crop"))
    assert np.array_equal(out, a[22:278, 72:328])


def test_training_rows_are_balanced_and_leave_the_generator_out():
    cls = np.repeat(np.arange(6), 100)
    idx = b.balanced_rows(cls, [1, 2, 4, 5])
    picked = np.bincount(cls[idx], minlength=6)
    assert picked.tolist() == [100, 25, 25, 0, 25, 25]
    assert len(set(idx.tolist())) == len(idx)
