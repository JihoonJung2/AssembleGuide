"""Kaggle 레고 사진 → 백본 임베딩 파일(npz). 헤드를 Kaggle + D1 로 같이 학습할 때 쓴다.

Kaggle GPU 에서 임베딩만 계산하고 결과 파일을 받아온다 (헤드 학습은 노트북 CPU 로 충분).
데이터셋 안의 모든 이미지를 훑어 종류를 모은다:
  - 폴더 이름이 종류인 경우 (LEGO brick images v1, 16종)
  - 한 폴더에 섞여 있고 파일 이름 앞부분이 종류인 경우 (예 "3001 brick 2x4 000L.png")
사진이 per_class 장 이상인 종류를 **전부** 임베딩한다 (종류 고르기는 d1_head_joint.py 에서:
경사 전부 제외 strict / 우리 새 블록과 같은 2x2 경사만 제외 diverse). Kaggle 은 한 번만 돌리면 된다.

    python experiments/exp2_recog/kaggle_embed.py --out-dir /kaggle/working/kaggle_emb
결과: kaggle_emb_{백본}.npz (emb (N,V,D) float16, labels, files)
    + kaggle_emb.yaml (고른 종류, 실행 기록)
"""

from __future__ import annotations

import argparse
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from class_sheet import make_sheet, make_thumb, thumb_name
from PIL import Image

from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.backbone import BACKBONES, build_transform, embed, load_backbone
from assembleguide.recog.views import views_of

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--n-classes", type=int, default=0, help="0 이면 조건에 맞는 종류 전부")
    p.add_argument("--per-class", type=int, default=200, help="종류당 사진 수")
    p.add_argument("--views", type=int, default=8, help="회전·뒤집기 보기 수 (D1 과 같게)")
    p.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        help="이 단어가 이름(부품 번호 제외)에 있는 종류는 아예 임베딩하지 않음 (기본: 없음)",
    )
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("data/kaggle_emb"))
    return p.parse_args()


def class_of(path: Path) -> str:
    """이미지 → 종류 이름. 파일 이름에 종류가 있으면 그것, 아니면 폴더 이름."""
    stem = path.stem
    tokens = stem.split()
    if len(tokens) >= 3 and re.match(r"^\d{3,}", tokens[0]):  # "3001 brick 2x4 000L"
        name = " ".join(tokens[:-1])
    else:
        name = path.parent.name
    return re.sub(r"\s+", " ", name.strip().lower())


def is_excluded(name: str, words: list[str]) -> bool:
    """부품 번호(첫 단어)는 빼고 설명에서만 제외 단어를 찾는다 ("3045" 의 45 에 걸리지 않게)."""
    desc = name.split(" ", 1)[1] if " " in name else name
    return any(w in desc for w in words)


def scan(root: Path) -> dict[str, list[Path]]:
    """데이터 폴더 전체 → 종류별 이미지 목록 (심볼릭 링크 따라감)."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for cur, _, files in os.walk(root, followlinks=True):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                p = Path(cur) / f
                groups[class_of(p)].append(p)
    return {k: sorted(v) for k, v in sorted(groups.items())}


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    groups = scan(args.data_root)
    if not groups:
        raise FileNotFoundError(f"{args.data_root} 아래에 이미지가 없음 (Dataset 을 붙였는지 확인)")
    print(f"[scan] 종류 {len(groups)}개 (사진 수)")
    for name, fs in groups.items():
        print(f"  {len(fs):6d}  {name}")
    excluded = [n for n in groups if is_excluded(n, args.exclude)]
    small = [n for n in groups if n not in excluded and len(groups[n]) < args.per_class]
    eligible = [n for n in groups if n not in excluded and n not in small]
    print(f"[제외] 단어 {args.exclude}: {excluded}")
    print(f"[제외] 사진 {args.per_class}장 미만 {small}")
    rng = random.Random(args.seed)
    n = args.n_classes or len(eligible)
    chosen = sorted(rng.sample(eligible, min(n, len(eligible))))
    print(f"[임베딩] {len(chosen)}종: {chosen}")
    files = {c: sorted(rng.sample(groups[c], args.per_class)) for c in chosen}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 눈으로 확인용: 종류마다 샘플 3장 + 전체 목록 그림
    (args.out_dir / "thumbs").mkdir(exist_ok=True)
    tiles = []
    for c in chosen:
        im = make_thumb(files[c][:3])
        im.save(args.out_dir / "thumbs" / thumb_name(c), quality=85)
        tiles.append((im, f"{c} ({len(groups[c])} imgs)", "gray"))
    make_sheet(tiles).save(args.out_dir / "classes_sheet.jpg", quality=85)
    print(f"[saved] {args.out_dir / 'classes_sheet.jpg'}")
    tf = build_transform(args.img_size)
    paths = [p for c in chosen for p in files[c]]
    labels = np.array([c for c in chosen for _ in files[c]])
    out_files = {}
    for bb in args.backbones:
        model, dim = load_backbone(bb, device)
        emb = np.zeros((len(paths), args.views, dim), np.float16)
        for i in range(0, len(paths), args.batch_size):
            batch = [
                np.asarray(Image.open(p).convert("RGB")) for p in paths[i : i + args.batch_size]
            ]
            for v in range(args.views):
                x = torch.stack([tf(Image.fromarray(views_of(a, args.views)[v])) for a in batch])
                emb[i : i + len(batch), v] = embed(model, x.to(device)).cpu().numpy()
            print(f"  [{bb}] {min(i + args.batch_size, len(paths))}/{len(paths)}")
        out = args.out_dir / f"kaggle_emb_{bb}.npz"
        np.savez_compressed(
            out, emb=emb, labels=labels, files=np.array([str(p) for p in paths]), classes=chosen
        )
        out_files[bb] = out
        print(f"[saved] {out}  {emb.shape}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    save_yaml(
        args.out_dir / "kaggle_emb.yaml",
        {
            **run_info(args, weights=out_files, git=git0),
            "stamp": stamp,
            "n_classes_found": len(groups),
            "counts": {n: len(v) for n, v in groups.items()},
            "excluded": excluded,
            "too_small": small,
            "chosen": chosen,
            "note": "임베딩 = 백본(고정) 출력, L2 정규화, 보기 순서는 recog/views.py",
        },
    )


if __name__ == "__main__":
    main()
