"""Kaggle 블록 종류를 눈으로 확인하는 그림.

1) kaggle_embed.py 가 종류마다 샘플 3장(thumbs/)과 전체 목록 그림(classes_sheet.jpg)을 만든다.
2) 이 스크립트를 노트북에서 돌리면, 헤드 학습 전에 어떤 종류가 strict / diverse 에 뽑히는지
   색 테두리로 표시한 그림(selection_preview.jpg)을 만든다. 규칙은 d1_head_joint.select_kaggle.

    python experiments/exp2_recog/class_sheet.py --kaggle-emb-dir data/kaggle_emb

색: 초록 = strict·diverse 둘 다 / 파랑 = diverse 에만(다른 규격 경사류) / 주황 = strict 에만
    빨강 = 우리 새 블록과 같은 모양이라 항상 제외
    회색 = 안 뽑힘 / 테크닉 제외 / 같은 부품 번호로 합쳐짐
(그림 글자는 영어: 기본 글꼴에 한글 없음)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

TILE_W, TILE_H, LABEL_H = 360, 120, 34


def thumb_name(cls: str) -> str:
    """종류 이름 → 파일 이름."""
    return re.sub(r"[^0-9a-z]+", "_", cls.lower()).strip("_") + ".jpg"


def make_thumb(paths: list[Path]) -> Image.Image:
    """샘플 사진 몇 장을 가로로 이어 붙인 작은 그림."""
    w = TILE_W // len(paths)
    out = Image.new("RGB", (TILE_W, TILE_H), "white")
    for i, p in enumerate(paths):
        im = ImageOps.contain(Image.open(p).convert("RGB"), (w, TILE_H))
        out.paste(im, (i * w + (w - im.width) // 2, (TILE_H - im.height) // 2))
    return out


def make_sheet(items: list[tuple[Image.Image, str, str]], cols: int = 4) -> Image.Image:
    """(그림, 글자, 테두리 색) 목록 → 한 장."""
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (TILE_W + 8), rows * (TILE_H + LABEL_H + 8)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (im, label, color) in enumerate(items):
        x, y = (k % cols) * (TILE_W + 8), (k // cols) * (TILE_H + LABEL_H + 8)
        sheet.paste(im, (x + 4, y + 4))
        draw.rectangle(
            [x + 1, y + 1, x + TILE_W + 6, y + TILE_H + LABEL_H + 6], outline=color, width=4
        )
        draw.text((x + 8, y + TILE_H + 8), label, fill="black")
    return sheet


def main() -> None:
    import numpy as np
    from d1_head_joint import _desc, merge_same_part, select_kaggle  # 노트북에서만 (torch 등)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--kaggle-emb-dir", type=Path, default=Path("data/kaggle_emb"))
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    hp = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]["head_train"]
    info = yaml.safe_load((args.kaggle_emb_dir / "kaggle_emb.yaml").read_text(encoding="utf-8"))
    raw = sorted(info["chosen"])
    canon = dict(zip(raw, merge_same_part(np.array(raw)).tolist(), strict=True))
    classes = sorted(set(canon.values()))
    picked = {m: set(select_kaggle(classes, m, hp, args.seed)) for m in ("strict", "diverse")}
    same = {
        c
        for c in classes
        if any(w in _desc(c) for w in hp["slope_words"])
        and any(w in _desc(c) for w in hp["same_shape_words"])
    }
    technic = {c for c in classes if any(w in _desc(c) for w in hp["exclude_words"])}
    items = []
    for r in raw:
        c = canon[r]
        if r != c:
            color, tag = "gray", f"MERGED -> {c.split()[0]}"
        elif c in technic:
            color, tag = "gray", "EXCLUDED technic"
        elif c in same:
            color, tag = "red", "EXCLUDED same shape"
        elif c in picked["strict"] and c in picked["diverse"]:
            color, tag = "green", "strict+diverse"
        elif c in picked["diverse"]:
            color, tag = "blue", "diverse"
        elif c in picked["strict"]:
            color, tag = "orange", "strict"
        else:
            color, tag = "gray", "-"
        thumb = args.kaggle_emb_dir / "thumbs" / thumb_name(r)
        im = (
            Image.open(thumb).convert("RGB")
            if thumb.exists()
            else Image.new("RGB", (TILE_W, TILE_H), "white")
        )
        items.append((im, f"{r}  [{tag}]", color))
        print(f"  {tag:20s} {r}")
    out = args.kaggle_emb_dir / "selection_preview.jpg"
    make_sheet(items).save(out, quality=90)
    print(f"[saved] {out}")
    print(f"strict {len(picked['strict'])}종, diverse {len(picked['diverse'])}종")
    print(f"같은 모양이라 제외: {sorted(same)}")
    print(f"테크닉이라 제외 {len(technic)}종, 종류 합침 {len(raw)} → {len(classes)}")


if __name__ == "__main__":
    main()
