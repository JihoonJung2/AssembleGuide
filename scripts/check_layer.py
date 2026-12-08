"""Visual test for side-view layer estimation."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from assembleguide.layer.estimate import (
    LayerConfig,
    estimate_layer,
)


def make_frame():
    frame = np.full(
        (400, 640, 3),
        220,
        dtype=np.uint8,
    )

    frame[300:320, 100:540] = (0, 150, 0)

    return frame


def add_block(frame, layer, color):
    output = frame.copy()

    height_px = 96
    bottom = 300 - (layer - 1) * height_px
    top = bottom - height_px

    output[top:bottom, 200:360] = color

    return output


def visualize(frame, result, cfg):
    output = frame.copy()

    for layer in range(3):
        height = layer * cfg.block_height_mm

        y = round(cfg.base_y - height * cfg.px_per_mm)

        cv2.line(
            output,
            (100, y),
            (540, y),
            (100, 100, 100),
            1,
        )

        cv2.putText(
            output,
            f"{height:.1f} mm",
            (450, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (50, 50, 50),
            1,
        )

    if result.bbox is not None:
        x, y, w, h = result.bbox

        cv2.rectangle(
            output,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 255),
            3,
        )

    if result.layer is None:
        layer_text = "UNKNOWN"
        color = (0, 255, 255)
    else:
        layer_text = str(result.layer)
        color = (0, 255, 0)

    if result.height_mm is None:
        height_text = "N/A"
    else:
        height_text = f"{result.height_mm:.1f} mm"

    panel = np.full(
        (90, output.shape[1], 3),
        35,
        dtype=np.uint8,
    )

    lines = [
        f"LAYER: {layer_text}",
        f"HEIGHT: {height_text}",
        f"STATUS: {result.reason.upper()}",
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            panel,
            line,
            (15, 23 + i * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    return np.vstack((panel, output))


def main():
    cfg = LayerConfig(
        base_y=300,
        px_per_mm=5,
    )

    empty = make_frame()

    layer1 = add_block(empty, 1, (0, 0, 255))

    layer2 = add_block(layer1, 2, (255, 0, 0))

    uncertain = empty.copy()
    uncertain[156:252, 200:360] = (255, 0, 0)

    cases = [
        ("layer1", empty, layer1),
        ("layer2", layer1, layer2),
        ("no_change", layer1, layer1.copy()),
        ("uncertain", empty, uncertain),
    ]

    output_dir = Path("results/layer")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, ref, cur in cases:
        result = estimate_layer(ref, cur, cfg)

        output = visualize(cur, result, cfg)

        path = output_dir / f"{name}.png"

        if not cv2.imwrite(str(path), output):
            raise RuntimeError(f"Save failed: {path}")

        print(
            f"[{name}] "
            f"layer={result.layer}, "
            f"height={result.height_mm}, "
            f"reason={result.reason}"
        )

        print("[saved]", path)

    print("Layer visual test complete")


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
