import argparse
from pathlib import Path

import cv2

from assembleguide.ar.overlay import draw
from assembleguide.board.pose import estimate_pose
from assembleguide.common.design import (
    load_blocks,
    load_design,
    resolve,
)


def main():
    frame = cv2.imread("docs/board/board_a4.png")

    if frame is None:
        raise FileNotFoundError("Board image not found")

    pose = estimate_pose(frame)

    if not pose.ok:
        raise RuntimeError("Board detection failed")

    print("Detected markers:", pose.markers)

    blocks = load_blocks()

    output_dir = Path("results/ar")
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for design_path in sorted(Path("designs").glob("D*.json")):
        design = load_design(str(design_path))
        placements = resolve(design, blocks)

        for placement in placements:
            output = draw(
                frame,
                pose,
                placement,
                total_steps=len(placements),
                status="pending",
            )

            path = output_dir / (f"{design['id']}_step{placement.step}.png")

            if not cv2.imwrite(str(path), output):
                raise RuntimeError(f"Save failed: {path}")

            print("[saved]", path)
            count += 1

    print(f"AR visual test complete: {count} images")


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
