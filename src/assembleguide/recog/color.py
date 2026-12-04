"""HSV 색 특징: 크롭에서 블록 색(색상각)만 뽑는다. 판 초록과 흰 종이·그림자는 뺀다."""

from __future__ import annotations

import cv2
import numpy as np


def color_feature(crop_bgr: np.ndarray, cfg: dict) -> np.ndarray:
    """BGR 크롭 → 블록 색상각의 단위 벡터 (cos, sin).

    색상(H)은 0~179 가 한 바퀴(빨강이 0 과 179 양쪽 끝)라 평균을 각도로 낸다.
    채도(S)·밝기(V)가 낮은 픽셀(흰 종이·그림자)과 판 초록(ignore_hue)은 뺀다.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i] for i in range(3))
    lo, hi = cfg["ignore_hue"]
    mask = (s >= cfg["sat_min"]) & (v >= cfg["val_min"]) & ~((h >= lo) & (h <= hi))
    hue = h[mask] if mask.any() else h.ravel()
    ang = hue.astype(np.float64) / 180.0 * 2 * np.pi
    vec = np.array([np.cos(ang).mean(), np.sin(ang).mean()])
    return vec / (np.linalg.norm(vec) + 1e-8)
