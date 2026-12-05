"""판 자세·판 펴기·변화 검출 테스트 (인쇄용 판 그림을 원근 변환한 가짜 프레임)."""

import cv2
import numpy as np
import pytest

from assembleguide.board.pose import RectifyGrid, estimate_pose, rectify
from assembleguide.change.diff import find_change

CHANGE = {"diff_thresh": 20, "l_weight": 0.4, "open_mm": 2, "min_area_mm2": 50}
OX, OY, STUD = 52.5, 57.0, 16.0


@pytest.fixture(scope="module")
def scene():
    sheet = cv2.imread("docs/board/board_a4.png")
    s = sheet.shape[1] / 297.0
    h, w = sheet.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[230, 60], [1080, 90], [1050, 680], [200, 650]])
    return sheet, s, cv2.getPerspectiveTransform(src, dst)


def shoot(scene, block=None):
    """block = (x, y, sx, sy) 칸이면 그 자리에 빨간 사각형."""
    sheet, s, H = scene
    img = sheet.copy()
    if block:
        x, y, sx, sy = block
        p0 = (round((OX + x * STUD + 1) * s), round((OY + y * STUD + 1) * s))
        p1 = (round((OX + (x + sx) * STUD - 1) * s), round((OY + (y + sy) * STUD - 1) * s))
        cv2.rectangle(img, p0, p1, (40, 40, 200), -1)
    return cv2.warpPerspective(img, H, (1280, 720), borderValue=(60, 80, 110))


def test_pose_and_rectify(scene):
    pose = estimate_pose(shoot(scene))
    assert pose.ok and pose.markers == [0, 1, 2, 3]
    grid = RectifyGrid()
    assert rectify(shoot(scene), pose, grid).shape[:2] == grid.size[::-1]


def test_stale_when_markers_hidden(scene):
    pose = estimate_pose(shoot(scene))
    blank = np.full((720, 1280, 3), 255, np.uint8)
    p2 = estimate_pose(blank, prev=pose)
    assert p2.stale and p2.ok and p2.markers == []


def test_change_finds_block_cells(scene):
    grid = RectifyGrid()
    empty = shoot(scene)
    pose = estimate_pose(empty)
    ref = rectify(empty, pose, grid)
    for cell in [(1, 1, 2, 2), (8, 3, 4, 2), (0, 4, 2, 2)]:
        reg = find_change(ref, rectify(shoot(scene, cell), pose, grid), grid, CHANGE)
        assert reg is not None and not reg.touches_edge
        x0, y0, x1, y1 = reg.bbox_mm
        x, y, sx, sy = cell
        assert abs(x0 - x * STUD) < 3 and abs(y0 - y * STUD) < 3
        assert abs(x1 - (x + sx) * STUD) < 3 and abs(y1 - (y + sy) * STUD) < 3


def test_no_change(scene):
    grid = RectifyGrid()
    f = shoot(scene)
    pose = estimate_pose(f)
    r = rectify(f, pose, grid)
    assert find_change(r, r.copy(), grid, CHANGE) is None


def test_color_blob_ignores_shadow(scene):
    """판을 어둡게(그림자) 해도 블록만 잡는다."""
    from assembleguide.change.diff import find_color_blob

    cfg = {
        **CHANGE,
        "color": {"plate_hue": [35, 90], "sat_min": 70, "val_min": 50, "plate_pad_mm": 6},
    }
    grid = RectifyGrid()
    f = shoot(scene, (8, 3, 2, 2))
    pose = estimate_pose(f)
    r = rectify(f, pose, grid)
    plate = cv2.inRange(cv2.cvtColor(r, cv2.COLOR_BGR2HSV), (35, 60, 30), (90, 255, 255)) > 0
    r = r.copy()
    r[: r.shape[0] // 2][plate[: r.shape[0] // 2]] //= 2  # 위쪽 절반 판을 그림자처럼 어둡게
    reg = find_color_blob(r, grid, cfg)
    assert reg is not None
    x0, y0, x1, y1 = reg.bbox_mm
    assert abs(x0 - 8 * STUD) < 3 and abs(x1 - 10 * STUD) < 3
