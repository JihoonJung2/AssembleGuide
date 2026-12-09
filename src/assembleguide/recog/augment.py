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
