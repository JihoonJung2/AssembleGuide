"""인식기 색·면적 단계 테스트 (백본 없이, 가짜 크롭)."""

import numpy as np
import pytest

from assembleguide.recog.recognizer import Recognizer

CFG = {
    "backbone": "none",
    "use_head": False,
    "use_color": True,
    "use_area": True,
    "area_tol": 0.25,
    "img_size": 224,
    "recog_batch": True,
    "color": {"sat_min": 80, "val_min": 50, "ignore_hue": [35, 85]},
}
BGR = {"R": (0, 0, 220), "B": (220, 60, 0), "Y": (0, 220, 230)}


def crop(color: str) -> np.ndarray:
    """가운데 블록 색, 가장자리 판 초록."""
    img = np.full((40, 40, 3), (40, 160, 40), np.uint8)
    img[8:32, 8:32] = BGR[color]
    return img


@pytest.fixture
def rec() -> Recognizer:
    r = Recognizer(CFG)
    for bid, area in [("R2x2", 1000), ("R2x4", 2000), ("B2x2", 1000), ("Y2x8", 4000)]:
        r.register(bid, [crop(bid[0])] * 3, [area] * 3)
    return r


def test_color_and_area(rec):
    assert rec.predict(crop("R"), 1050).block_id == "R2x2"
    assert rec.predict(crop("R"), 1900).block_id == "R2x4"
    assert rec.predict(crop("B"), 1000).block_id == "B2x2"
    assert rec.predict(crop("Y"), 4200).block_id == "Y2x8"


def test_same_color_same_area_stays_candidate(rec):
    rec.register("R2x2S", [crop("R")] * 3, [1000] * 3)
    p = rec.predict(crop("R"), 1000)
    assert set(p.candidates) == {"R2x2", "R2x2S"}  # 색·면적으로는 못 가름 → 모양(헤드) 몫


def test_registry_roundtrip(rec, tmp_path):
    path = tmp_path / "reg.npz"
    rec.save_registry(path)
    r2 = Recognizer(CFG)
    r2.load_registry(path)
    assert set(r2.bank) == set(rec.bank)
    assert r2.predict(crop("B"), 1000).block_id == "B2x2"


def test_fetch_head_md5(tmp_path):
    """헤드 파일 md5 가 설정과 다르면 에러, 같으면 경로 그대로 (네트워크 안 씀)."""
    import hashlib

    import pytest

    from assembleguide.recog.head import fetch_head

    p = tmp_path / "h.pt"
    p.write_bytes(b"head")
    md5 = hashlib.md5(b"head").hexdigest()
    assert fetch_head(p, {"repo_id": "x/y", "md5": {"bb": md5}}, "bb") == p
    with pytest.raises(ValueError):
        fetch_head(p, {"repo_id": "x/y", "md5": {"bb": "0" * 32}}, "bb")
    with pytest.raises(FileNotFoundError):
        fetch_head(tmp_path / "none.pt")
