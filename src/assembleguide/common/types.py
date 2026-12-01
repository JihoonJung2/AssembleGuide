"""모듈 사이에 주고받는 데이터 타입. 자세한 형식은 docs/data_format.md."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Prediction:
    """블록 인식 결과 (recog.predict 출력)."""

    block_id: str  # 최종 답 (예 "R2x2S")
    score: float  # 최종 후보와의 유사도 (백본/헤드 코사인). 백본을 안 쓰면 -면적 차이
    candidates: list[str] = field(default_factory=list)  # 색·면적으로 좁힌 뒤 남은 후보
