"""환경 차이 증강: 헤드 학습 크롭을 일부러 망가뜨려 카메라·조명이 달라도 같은 벡터가 나오게.

폰(약 4 px/mm)으로 찍은 D1 으로 학습한 헤드가 웹캠(약 2.25 px/mm, 조명 반사)에서 무너진 것
(트러블슈팅 30) 대책. 백본은 고정이라 학습 때 크롭마다 망가뜨린 사본을 몇 장 더 임베딩해서 쓴다.

망가뜨리는 것 (설정 recog.head_train.augment, 순서대로)
  1. 저해상도: 줄였다가 원래 크기로 다시 키움 (화소 수 부족 → 스터드 뭉개짐)
  2. 흐림: 가우시안 블러 (초점·움직임)
  3. 밝기·대비·채도·색상 흔들기 (노출·화이트밸런스). 색상은 조금만: 색은 HSV 단서가 따로 맡음
  4. 반사 얼룩: 흰 타원 얼룩을 섞음 (조명 반사로 윗면이 허옇게 뜸)
  5. JPEG 압축 (웹캠·영상 압축)
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def _u(rng: random.Random, lo_hi) -> float:
    lo, hi = lo_hi
    return rng.uniform(lo, hi)


def downscale(img: np.ndarray, factor: float) -> np.ndarray:
    """factor 배로 줄였다가 원래 크기로 (저해상도 흉내)."""
    h, w = img.shape[:2]
    small = cv2.resize(
        img, (max(8, round(w * factor)), max(8, round(h * factor))), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def color_jitter(
    img: np.ndarray, brightness: float, contrast: float, saturation: float, hue: float
) -> np.ndarray:
    """밝기·대비 배율, 채도 배율, 색상 이동(OpenCV H 단위)."""
    x = img.astype(np.float32)
    x = x * brightness
    x = (x - x.mean()) * contrast + x.mean()
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def glare(img: np.ndarray, rng: random.Random, radius: float, strength: float) -> np.ndarray:
    """흰 타원 얼룩(가우시안)을 섞는다. radius = 짧은 변 대비 크기, strength = 가운데 흰색 비율."""
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    r = radius * min(h, w)
    sx, sy = r * rng.uniform(0.6, 1.6), r * rng.uniform(0.6, 1.6)
    th = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(th) + dy * np.sin(th)
    v = -dx * np.sin(th) + dy * np.cos(th)
    a = strength * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + 255.0 * a, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    """JPEG 압축 후 다시 풀기."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def domain_augment(img: np.ndarray, rng: random.Random, cfg: dict) -> np.ndarray:
    """BGR 크롭 1장 → 환경을 바꾼 것처럼 망가뜨린 사본 (설정 head_train.augment)."""
    out = downscale(img, _u(rng, cfg["downscale"]))
    s = _u(rng, cfg["blur_sigma"])
    if s > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), s)
    b, c, sat, hue = cfg["brightness"], cfg["contrast"], cfg["saturation"], cfg["hue_shift"]
    out = color_jitter(
        out,
        rng.uniform(1 - b, 1 + b),
        rng.uniform(1 - c, 1 + c),
        rng.uniform(1 - sat, 1 + sat),
        rng.uniform(-hue, hue),
    )
    if rng.random() < cfg["glare_p"]:
        out = glare(out, rng, _u(rng, cfg["glare_radius"]), _u(rng, cfg["glare_strength"]))
    return jpeg(out, round(_u(rng, cfg["jpeg_quality"])))


def augment_copies(
    crops: list[np.ndarray], copies: int, cfg: dict, seed: int
) -> list[list[np.ndarray]]:
    """크롭마다 망가뜨린 사본 copies 장. 결과[j][i] = i번 크롭의 j번째 사본 (seed 고정)."""
    rng = random.Random(seed)
    return [[domain_augment(c, rng, cfg) for c in crops] for _ in range(copies)]


# ── 배경(주변) 증강: 옆 블록·2층 흉내 (트러블슈팅 42, README 7.10) ─────────────
# 등록·학습 크롭은 블록 하나가 초록 판 위에 혼자 있다. 실제 조립에선 크롭 여백(8 mm)에 옆 블록이 들어오거나(옆 붙임)
# 여백 전체가 아래 블록 윗면(2층)이다. 블록 픽셀은 그대로 두고 여백만 다른 블록 윗면 조각으로 바꾼 사본을 만든다.


def block_mask(img: np.ndarray, cfg: dict) -> np.ndarray | None:
    """BGR 크롭 → 블록 마스크 (판 초록이 아닌 진한 색 중 가장 큰 덩어리). 못 찾으면 None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo, hi = cfg["plate_hue"]
    m = (
        (hsv[..., 1] >= cfg["sat_min"])
        & (hsv[..., 2] >= cfg["val_min"])
        & ~((hsv[..., 0] >= lo) & (hsv[..., 0] <= hi))
    ).astype(np.uint8)
    k = max(3, round(min(img.shape[:2]) * 0.03) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.1 * m.size:
        return None
    # 스터드 구멍 그림자(어둡고 흐림)가 빠져 구멍 난 마스크 → 바깥 윤곽을 채움
    cs, _ = cv2.findContours(
        (lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cs, -1, 1, cv2.FILLED)
    return filled.astype(bool)


def block_surface(img: np.ndarray, cfg: dict) -> np.ndarray | None:
    """크롭에서 블록 윗면 안쪽 사각형 (여백 증강 재료). 못 찾으면 None."""
    m = block_mask(img, cfg)
    if m is None:
        return None
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    dy, dx = (y1 - y0) // 8, (x1 - x0) // 8  # 테두리 그림자 피해 안쪽만
    patch = img[y0 + dy : y1 - dy + 1, x0 + dx : x1 - dx + 1]
    return patch if patch.shape[0] >= 8 and patch.shape[1] >= 8 else None


def _fill(shape: tuple[int, int], patch: np.ndarray, rng: random.Random) -> np.ndarray:
    """patch 를 같은 배율 그대로 (h, w) 에 깔기: 90° 돌리고, 모자라면 이어 붙인 뒤 임의 위치에서 잘라냄.
    늘이지 않음 → 스터드 크기가 실제와 같음 (D1 크롭은 모두 같은 px/mm).
    """
    patch = np.rot90(patch, rng.randrange(4))
    h, w = shape
    ph, pw = patch.shape[:2]
    tiled = np.tile(patch, (-(-h // ph) + 1, -(-w // pw) + 1, 1))
    y, x = rng.randrange(tiled.shape[0] - h + 1), rng.randrange(tiled.shape[1] - w + 1)
    return tiled[y : y + h, x : x + w].copy()


def context_augment(
    img: np.ndarray, rng: random.Random, cfg: dict, donors: list[np.ndarray]
) -> np.ndarray:
    """BGR 크롭 1장 → 여백을 다른 블록 윗면으로 바꾼 사본. 블록을 못 찾으면 원본 그대로.

    stack(확률 p_stack): 블록을 stack_scale 배로 키우고(카메라에 가까움) 여백 전체 = 아래 블록 윗면.
    neighbor(나머지): 위·아래·왼쪽·오른쪽 중 sides 개 면의 여백 띠 = 옆 블록 윗면.
    """
    h, w = img.shape[:2]
    out = img.copy()
    if rng.random() < cfg["p_stack"]:
        s = _u(rng, cfg["stack_scale"])
        big = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)
        y0, x0 = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
        out = big[y0 : y0 + h, x0 : x0 + w].copy()
        m = block_mask(out, cfg)
        if m is None:
            return img
        donor = donors[rng.randrange(len(donors))]
        out[~m] = _fill((h, w), donor, rng)[~m]
        return out
    m = block_mask(img, cfg)
    if m is None:
        return img
    ys, xs = np.nonzero(m)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lo, hi = cfg["sides"]
    for side in rng.sample(["top", "bottom", "left", "right"], rng.randint(lo, hi)):
        sl = {
            "top": (slice(0, by0), slice(0, w)),
            "bottom": (slice(by1, h), slice(0, w)),
            "left": (slice(0, h), slice(0, bx0)),
            "right": (slice(0, h), slice(bx1, w)),
        }[side]
        region = out[sl]
        if region.shape[0] < 2 or region.shape[1] < 2:
            continue
        donor = donors[rng.randrange(len(donors))]
        keep = m[sl]  # 블록 픽셀은 안 덮음
        region[~keep] = _fill(region.shape[:2], donor, rng)[~keep]
    return out


def context_copies(
    crops: list[np.ndarray], copies: int, cfg: dict, seed: int
) -> list[list[np.ndarray]]:
    """크롭마다 배경 증강 사본 copies 장 (재료 = 같은 학습 크롭들의 블록 윗면). 결과[j][i]."""
    rng = random.Random(seed)
    donors = [p for p in (block_surface(c, cfg) for c in crops) if p is not None]
    if not donors:
        raise ValueError("배경 증강 재료(블록 윗면)를 하나도 못 찾음")
    return [[context_augment(c, rng, cfg, donors) for c in crops] for _ in range(copies)]
