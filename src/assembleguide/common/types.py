"""모듈 사이에 주고받는 데이터 타입. 자세한 형식은 docs/data_format.md."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BoardPose:
    """작업 판 자세 (board.estimate_pose 출력). H 는 영상 픽셀 → 판 좌표(mm) 호모그래피."""

    H: np.ndarray | None  # 3x3, 없으면 None (마커를 한 번도 못 찾음)
    markers: list[int] = field(default_factory=list)  # 이번 프레임에서 찾은 마커 ID
    stale: bool = False  # 마커가 모자라 직전 자세를 그대로 쓴 경우

    @property
    def ok(self) -> bool:
        """판 좌표로 바꿀 수 있는지."""
        return self.H is not None


@dataclass
class ChangeRegion:
    """기준 영상 대비 바뀐 영역 (change.find_change 출력). 좌표는 판 기준 mm."""

    mask: np.ndarray  # 펴진 영상 크기의 bool 마스크 (가장 큰 변화 덩어리)
    bbox_mm: tuple[float, float, float, float]  # x0, y0, x1, y1
    area_mm2: float
    touches_edge: bool  # 펴진 영상 가장자리에 닿음 = 판 밖에서 들어온 손·팔


@dataclass
class Prediction:
    """블록 인식 결과 (recog.predict 출력)."""

    block_id: str  # 최종 답 (예 "R2x2S")
    score: float  # 최종 후보와의 유사도 (백본/헤드 코사인). 백본을 안 쓰면 -면적 차이
    candidates: list[str] = field(default_factory=list)  # 색·면적으로 좁힌 뒤 남은 후보
