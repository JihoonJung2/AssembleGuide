"""인식기 색·면적 단계 테스트 (백본 없이, 가짜 크롭)."""

import numpy as np
import pytest
import torch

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


class _FakeBackbone(torch.nn.Module):
    """방향을 구분하는 가짜 백본: 이미지 위·아래·왼·오른쪽 절반의 평균 밝기 (4차원)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2] // 2, x.shape[-1] // 2
        parts = [x[..., :h, :], x[..., h:, :], x[..., :, :w], x[..., :, w:]]
        return torch.stack([p.mean(dim=(1, 2, 3)) for p in parts], dim=-1) + 3.0


def _wedge(side: str) -> np.ndarray:
    """한쪽만 밝은 빨강 크롭 (경사면 방향 흉내)."""
    img = crop("R")
    sl = {"top": np.s_[8:20, 8:32], "left": np.s_[8:32, 8:20]}[side]
    img[sl] = (90, 90, 255)
    return img


def test_register_views():
    """register_views=1 이면 등록 임베딩 (N, D), 4 면 (N, 4, D). 인식 크롭은 회전 안 함."""
    cfg = {**CFG, "backbone": "fake", "register_views": 1}
    r1 = Recognizer(cfg, model=_FakeBackbone())
    r1.register("R2x2S", [_wedge("top")] * 2, [1000] * 2)
    assert r1.bank["R2x2S"].emb.shape == (2, 4)

    r4 = Recognizer({**cfg, "register_views": 4}, model=_FakeBackbone())
    r4.register("R2x2S", [_wedge("top")] * 2, [1000] * 2)
    assert r4.bank["R2x2S"].emb.shape == (2, 4, 4)
    assert r4.features([_wedge("top")]).emb.shape == (1, 4)  # 인식 쪽은 그대로
    # 회전 보기를 넣으면 다른 방향(왼쪽 경사) 크롭과도 더 가까워진다
    q = r4.features([_wedge("left")]).emb[0]
    p1 = r1._flat_emb("R2x2S").mean(0)
    p4 = r4._flat_emb("R2x2S").mean(0)
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731
    assert cos(q, p4) > cos(q, p1)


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


def test_brightness_gain_invariant():
    """gain 정규화: 같은 크롭을 0.8배·1.2배 밝게 해도 블록 밝기가 target_l 로 같아진다."""
    import cv2

    from assembleguide.recog.brightness import block_mask, normalize_gain

    img = _wedge("top")
    outs = []
    for g in (0.8, 1.0, 1.2):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = np.clip(lab[..., 0] * g, 0, 255).astype(np.uint8)
        c = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        n = normalize_gain(c, 120, CFG["color"])
        m = block_mask(n, CFG["color"])
        outs.append(cv2.cvtColor(n, cv2.COLOR_BGR2LAB)[..., 0][m].mean())
    assert max(outs) - min(outs) < 4 and abs(outs[1] - 120) < 4


def test_brightness_norm_off_and_color_untouched():
    """brightness_norm none 이면 예전과 같고, gain 이어도 색 특징은 원본 크롭으로 계산."""
    cfg = {**CFG, "backbone": "fake", "register_views": 1, "target_l": 120}
    crops = [_wedge("top")]
    a = Recognizer(cfg, model=_FakeBackbone()).features(crops)
    b = Recognizer({**cfg, "brightness_norm": "none"}, model=_FakeBackbone()).features(crops)
    g = Recognizer({**cfg, "brightness_norm": "gain"}, model=_FakeBackbone()).features(crops)
    assert np.allclose(a.emb, b.emb)
    assert not np.allclose(a.emb, g.emb)
    assert np.allclose(a.hue, g.hue)


def test_proto_per_view():
    """per_view: 블록마다 회전 보기별 대표값 V개. 다른 방향 경사 크롭이 평균 1개보다 더 가깝다."""
    cfg = {**CFG, "backbone": "fake", "register_views": 4}
    rm = Recognizer({**cfg, "proto": "mean"}, model=_FakeBackbone())
    rp = Recognizer({**cfg, "proto": "per_view"}, model=_FakeBackbone())
    for r in (rm, rp):
        r.register("R2x2S", [_wedge("top")] * 2, [1000] * 2)
    assert rm._protos("R2x2S").shape == (1, 4)
    assert rp._protos("R2x2S").shape == (4, 4)
    q = rm.features([_wedge("left")]).emb[0]
    q = q / np.linalg.norm(q)
    assert (rp._protos("R2x2S") @ q).max() > (rm._protos("R2x2S") @ q).max()
    # 회전 보기 없이 등록했으면 per_view 도 평균 1개
    r1 = Recognizer({**cfg, "register_views": 1, "proto": "per_view"}, model=_FakeBackbone())
    r1.register("R2x2S", [_wedge("top")] * 2, [1000] * 2)
    assert r1._protos("R2x2S").shape == (1, 4)


def test_registry_tag_mismatch(tmp_path):
    """밝기 정규화·회전 보기 설정이 다르면 등록 파일을 못 읽는다 (조용히 틀리지 않게)."""
    cfg = {**CFG, "backbone": "fake", "register_views": 1, "target_l": 120}
    r = Recognizer({**cfg, "brightness_norm": "none"}, model=_FakeBackbone())
    r.register("R2x2", [crop("R")] * 2, [1000] * 2)
    path = tmp_path / "reg.npz"
    r.save_registry(path)
    assert Recognizer(cfg, model=_FakeBackbone()).load_registry(path) == ["R2x2"]
    for over in ({"brightness_norm": "gain"}, {"register_views": 4}):
        with pytest.raises(ValueError):
            Recognizer({**cfg, **over}, model=_FakeBackbone()).load_registry(path)
