"""위에서 본 블록 사진의 보기 변형: 회전 4 × 좌우 뒤집기 2. 돌리거나 뒤집어도 같은 블록이다.

헤드 학습에서 사진 수를 불릴 때 쓴다 (Kaggle 임베딩과 D1 임베딩이 같은 변형을 쓰도록 한 곳에 둔다).
"""

from __future__ import annotations

import numpy as np

MAX_VIEWS = 8


def views_of(img: np.ndarray, n: int = MAX_VIEWS) -> list[np.ndarray]:
    """이미지(H, W, C) → 보기 n 개 (원본, 90·180·270도, 뒤집은 것의 4회전 순)."""
    out = []
    for flip in (False, True):
        base = img[:, ::-1] if flip else img
        out += [np.ascontiguousarray(np.rot90(base, k)) for k in range(4)]
    return out[:n]
