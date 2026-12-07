import numpy as np

from assembleguide.ar.overlay import (
    draw,
    placement_polygon,
    project_points,
)
from assembleguide.common.design import (
    load_blocks,
    load_design,
    resolve,
)
from assembleguide.common.types import BoardPose


def make_pose():
    return BoardPose(
        H=np.eye(3, dtype=np.float64),
        markers=[0, 1, 2, 3],
    )


def get_placements(design_id="D01"):
    blocks = load_blocks()
    design = load_design(f"designs/{design_id}.json")
    return resolve(design, blocks)


def test_project_points():
    pose = BoardPose(
        H=np.array(
            [
                [0.5, 0, -10],
                [0, 0.5, -20],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
    )

    points = np.array(
        [
            [0, 0],
            [16, 32],
        ],
        dtype=np.float32,
    )

    expected = np.array(
        [
            [20, 40],
            [52, 104],
        ]
    )

    result = project_points(points, pose)

    assert np.allclose(result, expected)


def test_placement_polygon():
    pose = make_pose()
    placement = get_placements()[0]

    polygon = placement_polygon(placement, pose)

    expected = np.array(
        [
            [16, 16],
            [80, 16],
            [80, 48],
            [16, 48],
        ]
    )

    assert np.allclose(polygon, expected)


def test_rotated_placement():
    pose = make_pose()
    placement = get_placements("D03")[3]

    polygon = placement_polygon(placement, pose)

    expected = np.array(
        [
            [0, 32],
            [32, 32],
            [32, 96],
            [0, 96],
        ]
    )

    assert placement.rot == 90
    assert np.allclose(polygon, expected)


def test_layer2_placement():
    pose = make_pose()
    placement = get_placements("D03")[5]

    polygon = placement_polygon(placement, pose)

    expected = np.array(
        [
            [32, 0],
            [64, 0],
            [64, 64],
            [32, 64],
        ]
    )

    assert placement.layer == 2
    assert np.allclose(polygon, expected)


def test_draw_overlay():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = make_pose()
    placement = get_placements()[0]

    output = draw(frame, pose, placement, 5)

    assert output.shape == (590, 640, 3)
    assert output[140, 30, 2] > 0
    assert np.count_nonzero(frame) == 0


def test_missing_board_pose():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = BoardPose(H=None)
    placement = get_placements()[0]

    output = draw(frame, pose, placement, 5)

    assert output.shape == (590, 640, 3)
    assert np.array_equal(output[110:], frame)


def test_stale_board_pose():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    pose = BoardPose(
        H=np.eye(3),
        stale=True,
    )

    placement = get_placements()[0]

    output = draw(frame, pose, placement, 5)

    assert output.shape == (590, 640, 3)
    assert np.array_equal(output[110:], frame)


def test_assembly_complete():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = make_pose()

    output = draw(frame, pose, None, 5)

    assert output.shape == (590, 640, 3)
    assert np.array_equal(output[110:], frame)
