"""실시간 앱의 작은 규칙들 (세션 이름, 측면 시간 차이, 등록 사진 고르기, 연쇄 오류 방지)."""

from types import SimpleNamespace as N

import pytest

from assembleguide.app import default_side_offset, later_step_block, pick_support, session_of


def test_session_of():
    assert session_of("x/D02_P1_03_TOP.mp4", "y/D02_P1_03_SIDE.mp4") == "D02_P1_03"
    with pytest.raises(ValueError):
        session_of("D02_P1_03_TOP.mp4", "D02_P1_04_SIDE.mp4")
    with pytest.raises(ValueError):
        session_of("D02_P1_03.mp4", "D02_P1_03_SIDE.mp4")


def test_default_side_offset():
    cal = {"side_offset_s": {"D01_P1_01": 1.3}}
    assert default_side_offset(cal, "D01_P1_01") == 1.3
    assert default_side_offset(cal, "D02_P1_01") is None
    assert default_side_offset({}, "D01_P1_01") is None


def test_pick_support_one_crop_per_placement():
    rows = [
        {"block_id": "R2x2S", "placement": "p0", "path": "a"},
        {"block_id": "R2x2S", "placement": "p0", "path": "b"},  # 같은 놓기 → 건너뜀
        {"block_id": "B2x2S", "placement": "q0", "path": "c"},
        {"block_id": "R2x2S", "placement": "p1", "path": "d"},
        {"block_id": "R2x2S", "placement": "p2", "path": "e"},
    ]
    assert [r["path"] for r in pick_support(rows, "R2x2S", 2)] == ["a", "d"]
    assert len(pick_support(rows, "R2x2S", 5)) == 3  # 부족하면 있는 만큼 (호출부에서 에러)


def obs(block, changed=True):
    return N(change_detected=changed, brick_id=block)


PLAN = [N(block="R2x4"), N(block="B2x2"), N(block="Y2x8")]


def test_later_step_block():
    # 2단계(B2x2) 보류 중 3단계 Y2x8 이 보임 → 연쇄 오류로 보지 않음
    assert later_step_block([obs("Y2x8")] * 5, PLAN, accepted=1)
    # 지금 단계 블록이면 아님
    assert not later_step_block([obs("B2x2")] * 5, PLAN, accepted=1)
    # 설계에 없는 블록(진짜 잘못 놓음)이면 아님
    assert not later_step_block([obs("R2x2S")] * 5, PLAN, accepted=1)
    # 이미 지난 단계 블록이면 아님
    assert not later_step_block([obs("R2x4")] * 5, PLAN, accepted=1)
    assert not later_step_block([obs(None, False)] * 5, PLAN, accepted=1)
    assert not later_step_block([obs("Y2x8")] * 5, PLAN, accepted=3)
