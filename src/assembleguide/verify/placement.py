"""관측 → 설계 비교에 쓰는 작은 규칙들 (실시간 앱·D2 진단 스크립트 공용).

orientation: 블록 각도 → 회전(0/90), snap: 판 mm 중심 → 왼쪽 위 칸,
can_advance: 다수결 결과로 다음 단계로 넘어갈지.
"""

from __future__ import annotations


def orientation(angle, block, angle_tol):
    """각도(도) → (회전 0/90, 발자국 방향). 정사각 블록은 (None, 0), 애매하면 (None, None)."""
    if block["w"] == block["h"]:
        return None, 0
    if angle is None:
        return None, None
    a = angle % 180
    d0, d90 = min(a, 180 - a), abs(a - 90)
    if min(d0, d90) > angle_tol:
        return None, None
    rot = 0 if d0 <= d90 else 90
    return rot, rot


def snap(cx, cy, sx, sy, stud_mm, tol):
    """블록 중심(mm)·크기(칸) → 왼쪽 위 칸. 칸 경계에서 tol(칸) 넘게 어긋나면 (None, None)."""
    if cx is None or cy is None:
        return None, None
    x, y = cx / stud_mm - sx / 2, cy / stud_mm - sy / 2
    ix, iy = round(x), round(y)
    if max(abs(x - ix), abs(y - iy)) > tol:
        return None, None
    return ix, iy


def can_advance(
    status,
    votes,
    total,
    supporting,
    min_frames: int = 3,
    min_votes: int = 3,
    min_fraction: float = 0.6,
) -> bool:
    """다수결이 CORRECT 이고 표가 충분하면 다음 단계로."""
    return (
        status == "CORRECT"
        and total >= min_frames
        and votes >= min_votes
        and votes / total >= min_fraction
        and supporting >= min_votes
    )
