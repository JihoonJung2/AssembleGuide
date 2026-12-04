"""변화 검출: 기준(빈 판 또는 직전 확정 상태)과 지금의 펴진 영상을 비교해 방금 놓은 블록 찾기."""

from assembleguide.change.diff import find_change

__all__ = ["find_change"]
