"""상단·측면 영상의 시간 차이(측면 = 상단 + offset 초) 추정.

두 영상의 프레임 간 움직임 양(손이 들어오고 나가는 그래프)을 만들고,
측면 그래프를 앞뒤로 밀어 가며 상단 그래프와 가장 잘 겹치는 시간 차이를 찾는다 (교차상관).
폰 2대로 따로 녹화한 D2 영상용. 웹캠 2대 동시 녹화(scripts/record.py)는 offset 0.

    python scripts/estimate_side_offset.py --session D02_P1_01
    python scripts/estimate_side_offset.py --top x_TOP.mp4 --side x_SIDE.mp4

결과의 corr(상관)이 낮으면(대략 0.5 미만) 믿지 말고 preview_d2_frames.py 로 눈으로 확인.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

RAW = Path("C:/AssembleGuide_data/raw")


def motion_signal(path: Path, width: int = 160) -> tuple[np.ndarray, float]:
    """영상 → 프레임마다 직전 프레임과의 평균 밝기 차이, fps."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    values, prev = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        small = cv2.resize(
            frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA
        )
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(
            np.float32
        )
        values.append(0.0 if prev is None else float(np.abs(gray - prev).mean()))
        prev = gray
    cap.release()
    return np.asarray(values), fps


def resample(signal: np.ndarray, fps: float, step: float, length_s: float) -> np.ndarray:
    """같은 시간 간격(step 초)으로 다시 뽑기 (두 영상 fps 가 달라도 비교 가능하게)."""
    t_src = np.arange(len(signal)) / fps
    return np.interp(np.arange(0, length_s, step), t_src, signal, left=0.0, right=0.0)


def best_offset(
    top: np.ndarray, side: np.ndarray, step: float, max_lag_s: float
) -> tuple[float, float, float]:
    """(offset 초, 상관, 2등 상관). offset = 측면 시각 - 상단 시각."""

    def norm(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-9)

    a, b = norm(top), norm(side)
    lags = np.arange(-round(max_lag_s / step), round(max_lag_s / step) + 1)
    scores = []
    for k in lags:  # side[t + k] 와 top[t] 비교
        if k >= 0:
            x, y = a[: len(a) - k], b[k : k + len(a) - k]
        else:
            x, y = a[-k:], b[: len(b) + k]
        n = min(len(x), len(y))
        scores.append(float(np.dot(x[:n], y[:n]) / n) if n > 10 else -1.0)
    scores = np.asarray(scores)
    i = int(np.argmax(scores))
    # 2등: 1등 주변 ±1초는 빼고 (같은 봉우리)
    far = np.abs(lags - lags[i]) * step > 1.0
    second = float(scores[far].max()) if far.any() else float("nan")
    return float(lags[i] * step), float(scores[i]), second


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--session", help="세션 ID (예 D02_P1_01) → 원본 폴더에서 _TOP/_SIDE 영상")
    p.add_argument("--top", type=Path)
    p.add_argument("--side", type=Path)
    p.add_argument("--raw", type=Path, default=RAW, help="원본 영상 폴더 (d2_top/, d2_side/)")
    p.add_argument("--max-lag", type=float, default=10.0, help="찾을 최대 시간 차이(초)")
    p.add_argument("--step", type=float, default=1 / 30, help="비교 간격(초)")
    a = p.parse_args()
    if a.session:
        a.top = a.top or a.raw / "d2_top" / f"{a.session}_TOP.mp4"
        a.side = a.side or a.raw / "d2_side" / f"{a.session}_SIDE.mp4"
    if not a.top or not a.side:
        p.error("--session 또는 --top/--side 를 주기")

    top, fps_t = motion_signal(a.top)
    side, fps_s = motion_signal(a.side)
    length = max(len(top) / fps_t, len(side) / fps_s)
    off, corr, second = best_offset(
        resample(top, fps_t, a.step, length),
        resample(side, fps_s, a.step, length),
        a.step,
        a.max_lag,
    )
    print(f"top  {a.top.name}: {len(top)} frames @ {fps_t:.2f} fps")
    print(f"side {a.side.name}: {len(side)} frames @ {fps_s:.2f} fps")
    print(f"side_offset_s = {off:+.2f}   (corr {corr:.2f}, 2등 {second:.2f})")
    if corr < 0.5 or (np.isfinite(second) and corr - second < 0.1):
        print("[주의] 상관이 낮거나 2등과 차이가 작음 → 눈으로 확인 (preview_d2_frames.py)")


if __name__ == "__main__":
    main()
