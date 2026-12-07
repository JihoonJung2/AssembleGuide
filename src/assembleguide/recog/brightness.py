"""밝기 정규화: 크롭마다 블록 픽셀의 평균 밝기를 같은 값(target_l)으로 맞춘다.

카메라 자동 노출이 영상마다 달라서 같은 블록도 밝기가 달리 찍힌다. 노출은 밝기에 곱해지는
배율이라 (gain) Lab 의 L(밝기)만 target_l / 평균 L 배 한다. 색(a, b)은 그대로.
블록 픽셀은 color_feature 와 같은 기준 (채도·밝기 충분 + 판 초록 아님).
백본 입력에만 쓰고, 색(HSV)·면적은 원본 크롭으로 계산한다.
"""

from __future__ import annotations

import cv2
import numpy as np


def block_mask(crop_bgr: np.ndarray, color_cfg: dict) -> np.ndarray:
    """블록 픽셀 마스크 (recog.color 기준: 흰 종이·그림자·판 초록 제외)."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i] for i in range(3))
    lo, hi = color_cfg["ignore_hue"]
    return (s >= color_cfg["sat_min"]) & (v >= color_cfg["val_min"]) & ~((h >= lo) & (h <= hi))


def normalize_gain(crop_bgr: np.ndarray, target_l: float, color_cfg: dict) -> np.ndarray:
    """블록 픽셀 평균 L 이 target_l 이 되게 L 채널 전체에 같은 배율을 곱한 BGR 크롭."""
    mask = block_mask(crop_bgr, color_cfg)
    if not mask.any():
        return crop_bgr
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    gain = target_l / max(float(lab[..., 0][mask].mean()), 1.0)
    lab[..., 0] = np.clip(lab[..., 0].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
