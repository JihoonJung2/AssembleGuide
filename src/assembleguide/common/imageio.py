"""이미지 읽기·저장 (한글 경로 OK: np.fromfile / tofile) 과 미리보기 타일."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    """이미지 파일 → BGR 배열."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    return im


def save_jpg(path: Path, image: np.ndarray, quality: int = 92) -> None:
    """BGR 배열 → JPG 파일."""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    buf.tofile(str(path))


def save_frame(path: Path, image: np.ndarray) -> None:
    """AR 스냅샷 저장 (품질 95)."""
    save_jpg(path, image, quality=95)


def tile(frame, label, width=520, height=390) -> np.ndarray:
    """프레임을 라벨 붙은 고정 크기 칸에 맞춰 넣기 (None 이면 'FRAME UNAVAILABLE')."""
    out = np.full((height, width, 3), 245, np.uint8)
    cv2.putText(out, label, (9, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 20, 20), 1, cv2.LINE_AA)
    if frame is None:
        cv2.putText(
            out,
            "FRAME UNAVAILABLE",
            (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 200),
            2,
        )
        return out
    h, w = frame.shape[:2]
    scale = min((width - 12) / w, (height - 40) / h)
    resized = cv2.resize(
        frame,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    rh, rw = resized.shape[:2]
    x = (width - rw) // 2
    y = 32 + (height - 36 - rh) // 2
    out[y : y + rh, x : x + rw] = resized
    return out
