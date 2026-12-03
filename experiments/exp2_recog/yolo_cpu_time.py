"""실험 2: 노트북 CPU 에서 YOLO11n-cls 재학습 시간 (새 블록 추가 시간).

정확도는 yolo_curve.py(Kaggle GPU)에서 잰다. 여기선 **시간만** 잰다.
학습 시간은 사진 내용이 아니라 장수·입력 크기(224)·epoch 에 달려 있어서, 우리 촬영 크롭
(P_data_preprocessed*)을 블록 6종 × N장으로 채워(모자라면 같은 크롭 반복) 같은 설정으로 학습한다.

    python experiments/exp2_recog/yolo_cpu_time.py
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml
from slope_check import LABEL_MAP, load_crops


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data-dirs",
        nargs="+",
        type=Path,
        default=[Path("P_data_preprocessed"), Path("P_data_preprocessed2")],
    )
    p.add_argument("--n-per-class", nargs="+", type=int, default=[5, 20, 50, 150])
    p.add_argument("--n-classes", type=int, default=6, help="Kaggle 시험 6종과 맞춤")
    p.add_argument("--model", default="yolo11n-cls.pt")
    p.add_argument("--epochs", type=int, default=50, help="yolo_curve.py 와 같게")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--work-dir", type=Path, default=Path("runs/yolo_cpu"))
    return p.parse_args()


def make_dir(df: pd.DataFrame, classes: list[str], n: int, root: Path) -> None:
    """블록당 n 장 (크롭이 모자라면 반복 복사, 이름만 다르게)."""
    shutil.rmtree(root, ignore_errors=True)
    for c in classes:
        paths = df[df.block_id == c].path.tolist()
        for split in ("train", "val"):
            d = root / split / c
            d.mkdir(parents=True)
            for j in range(n if split == "train" else 1):
                src = Path(paths[j % len(paths)])
                shutil.copy2(src, d / f"{j:04d}{src.suffix}")


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    df = load_crops(args.data_dirs)
    classes = sorted(set(LABEL_MAP.values()) & set(df.block_id))[: args.n_classes]
    print(f"[data] 블록 {classes}  CPU 스레드 {torch.get_num_threads()}")

    rows = []
    for n in args.n_per_class:
        root = args.work_dir / "data" / f"n{n}"
        make_dir(df, classes, n, root)
        model = YOLO(args.model)
        t0 = time.perf_counter()
        model.train(
            data=str(root),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=min(args.batch, n * len(classes)),
            workers=args.workers,
            seed=args.seed,
            val=False,
            device="cpu",
            project=str(args.work_dir.resolve() / "train"),
            name=f"n{n}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        sec = time.perf_counter() - t0
        rows.append(
            {
                "method": "yolo11n_cls",
                "device": "laptop_cpu",
                "n_classes": len(classes),
                "train_images_per_class": n,
                "train_images_total": n * len(classes),
                "epochs": args.epochs,
                "add_block_sec": round(sec, 1),
            }
        )
        print(f"  N={n:3d}  재학습 {sec:.0f}s ({sec / 60:.1f}분)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_yolo_cpu_{datetime.now():%y%m%d}"
    pd.DataFrame(rows).to_csv(args.out_dir / f"{stem}.csv", index=False)
    cfg = {
        **{
            k: (
                [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
            )
            for k, v in vars(args).items()
        },
        "classes": classes,
        "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "ultralytics": __import__("ultralytics").__version__,
        "note": "시간만 측정(정확도는 Kaggle yolo_curve.py). 크롭이 모자라면 같은 크롭 반복.",
    }
    (args.out_dir / f"{stem}.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"[saved] {args.out_dir / stem}.csv / .yaml")


if __name__ == "__main__":
    main()
