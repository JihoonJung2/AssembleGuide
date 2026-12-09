import random

import numpy as np
import yaml

from assembleguide.recog.augment import augment_copies, domain_augment, downscale, glare

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))["recog"]["head_train"][
    "augment"
]


def _img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 200, (120, 100, 3), dtype=np.uint8)


def test_shape_and_dtype_kept():
    out = domain_augment(_img(), random.Random(0), CFG)
    assert out.shape == (120, 100, 3) and out.dtype == np.uint8


def test_same_seed_same_copies():
    a = augment_copies([_img()], 2, CFG, seed=3)
    b = augment_copies([_img()], 2, CFG, seed=3)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))
    assert len(a) == 2 and len(a[0]) == 1


def test_downscale_loses_detail():
    img = _img()
    assert np.abs(downscale(img, 0.3).astype(int) - img).mean() > 5


def test_glare_brightens():
    img = np.full((80, 80, 3), 60, np.uint8)
    assert glare(img, random.Random(0), 0.3, 0.9).mean() > img.mean() + 5
