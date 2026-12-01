"""실험 2 baseline: YOLO11n-cls 재학습 곡선 (블록당 5/20/50/150장) vs 등록 방식.

새 블록이 생기면 YOLO 는 그 블록 사진으로 '재학습'해야 하고, 우리 방식은 '등록'만 한다.
같은 시험 6종·같은 문제로 재서 "필요한 사진 수·새 블록 추가 시간 vs 정확도"를
한 그래프로 그린다.

공정 비교 규칙
  - 학습 사진: 시험 6종 각각의 등록용 풀(splits/kaggle_test_pool.json 의 support 150장)
    에서만 뽑는다.
    N 이 커져도 앞 N 장을 그대로 포함(5 ⊂ 20 ⊂ 50 ⊂ 150).
  - 평가: 등록 방식과 같은 600판 (fewshot_episodes_pool_seed0.json 의 5-shot 판, 문제 사진 동일).
    YOLO 는 6종 확률 중 그 판의 5종만 보고 답한다 → 같은 5-way. 6종 전체 정확도도 따로 기록.
  - 문제 사진은 학습·모델 선택에 안 쓴다: 검증 없이 고정 epoch 학습 후
    마지막 가중치(last.pt)를 쓴다.

    python experiments/exp2_recog/yolo_curve.py --data-root "<...>/LEGO brick images v1"
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from backbone_fewshot import find_data_root, list_images

DATASET_NAME = "kaggle_lego16"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, default=None, help="없으면 /kaggle/input 자동 탐색")
    p.add_argument("--n-per-class", nargs="+", type=int, default=[5, 20, 50, 150])
    p.add_argument("--repeats", type=int, default=1, help="N 마다 학습 사진을 바꿔 반복할 횟수")
    p.add_argument("--model", default="yolo11n-cls.pt", help="ImageNet 사전학습 YOLO11n-cls")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--eval-shot", default="5", help="평가에 쓸 에피소드 묶음 (문제 사진만 씀)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--work-dir", type=Path, default=Path("runs/yolo"), help="학습 폴더·가중치")
    p.add_argument("--head-csv", type=Path, default=None, help="등록 방식 결과 (그래프에 같이)")
    return p.parse_args()


def link_or_copy(src: Path, dst: Path) -> None:
    """심볼릭 링크 (안 되면 복사). 원본 사진을 복제하지 않으려고."""
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def make_train_dir(
    files: dict[str, dict[str, Path]], pool: dict, n: int, rep: int, args
) -> tuple[Path, list[str]]:
    """블록당 n 장 학습 폴더 (Ultralytics 분류 형식: train/블록/사진). 반환: 폴더, 쓴 사진 이름."""
    root = args.work_dir / "data" / f"n{n}_r{rep}"
    shutil.rmtree(root, ignore_errors=True)
    used = []
    for c in sorted(pool):
        names = sorted(pool[c]["support"])
        random.Random(args.seed + rep).shuffle(names)  # 반복마다 다른 순서, N 끼리는 포함 관계
        d = root / "train" / c
        d.mkdir(parents=True)
        for name in names[:n]:
            link_or_copy(files[c][name], d / name)
            used.append(f"{c}/{name}")
    # Ultralytics 는 val 폴더를 요구한다. 학습 사진을 그대로 둬서 문제 사진이 새지 않게 한다
    # (학습 중 검증은 끄고, 모델 선택 없이 last.pt 사용).
    shutil.copytree(root / "train", root / "val", symlinks=True)
    return root, used


@torch.no_grad()
def predict_probs(model, paths: list[Path], args) -> np.ndarray:
    """(N, 클래스 수) 확률. 클래스 순서는 model.names."""
    out = []
    for i in range(0, len(paths), 256):
        res = model.predict(
            [str(p) for p in paths[i : i + 256]], imgsz=args.imgsz, verbose=False, batch=64
        )
        out += [r.probs.data.cpu().numpy() for r in res]
    return np.stack(out)


def episode_acc(probs: dict[str, np.ndarray], class_idx: dict[str, int], episodes) -> np.ndarray:
    """판마다 5종 확률만 보고 고른 정확도 (등록 방식과 같은 5-way)."""
    accs = []
    for ep in episodes:
        way = list(ep)
        cols = [class_idx[c] for c in way]
        correct = total = 0
        for label, c in enumerate(way):
            p = probs[c][ep[c]["q"]][:, cols]
            correct += int((p.argmax(1) == label).sum())
            total += len(ep[c]["q"])
        accs.append(correct / total)
    return np.array(accs)


def plot(df: pd.DataFrame, head_df: pd.DataFrame | None, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    if head_df is not None:
        for m, g in head_df.groupby("method"):
            ls = "-" if m.endswith("_head") else ":"
            ax.plot(g["shots"], g["accuracy_mean"], marker="o", ls=ls, label=f"{m} (register)")
    g = df.groupby("shots", as_index=False)["accuracy_mean"].mean()
    ax.plot(
        g["shots"], g["accuracy_mean"], marker="s", color="k", lw=2, label="yolo11n-cls (retrain)"
    )
    ax.set_xscale("log")
    ticks = sorted(set(df["shots"]) | (set(head_df["shots"]) if head_df is not None else set()))
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("images per new block (log)")
    ax.set_ylabel("5-way accuracy")
    ax.set_title(f"{DATASET_NAME} test classes: register vs retrain")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 0 if torch.cuda.is_available() else "cpu"

    root = args.data_root or find_data_root()
    cls = yaml.safe_load((args.splits_dir / "kaggle_classes.yaml").read_text(encoding="utf-8"))
    pool_path = args.splits_dir / "kaggle_test_pool.json"
    ep_path = args.splits_dir / "fewshot_episodes_pool_seed0.json"
    if not pool_path.exists() or not ep_path.exists():
        raise FileNotFoundError(
            "등록용/문제용 풀이 없음: head_fewshot.py 를 먼저 돌려 splits/ 를 만들 것"
        )
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    episodes = json.loads(ep_path.read_text(encoding="utf-8"))["shots"][args.eval_shot]
    assert sorted(pool) == sorted(cls["test"]), "풀과 시험 6종이 다름"
    files = {c: {f.name: f for f in fs} for c, fs in list_images(root, cls["test"]).items()}
    query_paths = {c: [files[c][n] for n in pool[c]["query"]] for c in sorted(pool)}
    print(f"[data] {root}  device={device}  문제 {sum(map(len, query_paths.values()))}장")

    rows, used_all = [], {}
    for n in args.n_per_class:
        for rep in range(args.repeats):
            data_dir, used = make_train_dir(files, pool, n, rep, args)
            used_all[f"n{n}_r{rep}"] = len(used)
            model = YOLO(args.model)
            t0 = time.perf_counter()
            model.train(
                data=str(data_dir),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=min(args.batch, n * len(pool)),
                seed=args.seed + rep,
                deterministic=True,
                val=False,
                device=device,
                project=str(args.work_dir.resolve() / "train"),
                name=f"n{n}_r{rep}",
                exist_ok=True,
                plots=False,
                verbose=False,
            )
            train_sec = time.perf_counter() - t0
            last = Path(model.trainer.save_dir) / "weights" / "last.pt"
            model = YOLO(str(last))
            class_idx = {name: i for i, name in model.names.items()}
            probs = {c: predict_probs(model, ps, args) for c, ps in query_paths.items()}
            accs = episode_acc(probs, class_idx, episodes)
            all6 = np.concatenate(
                [probs[c].argmax(1) == class_idx[c] for c in sorted(probs)]
            ).mean()
            rows.append(
                {
                    "dataset": DATASET_NAME,
                    "method": "yolo11n_cls",
                    "backbone": "yolo11n_cls",
                    "shots": n,
                    "n_way": len(next(iter(episodes))),
                    "episodes": len(accs),
                    "accuracy_mean": round(float(accs.mean()), 4),
                    "accuracy_std": round(float(accs.std()), 4),
                    "train_images_per_class": n,
                    "add_block_sec": round(train_sec, 1),  # 새 블록 추가 = 전체 재학습 시간
                    "repeat": rep,
                    "acc_6way_all_queries": round(float(all6), 4),
                    "accuracy_ci95": round(float(1.96 * accs.std() / np.sqrt(len(accs))), 4),
                }
            )
            print(
                f"  N={n:3d} r{rep}  5-way {accs.mean():.4f}  6종 {all6:.4f}"
                f"  재학습 {train_sec:.0f}s"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_yolo_{datetime.now():%y%m%d}"
    df = pd.DataFrame(rows)
    df.drop(columns="accuracy_ci95").to_csv(args.out_dir / f"{stem}.csv", index=False)
    head_csv = args.head_csv or next(iter(sorted(args.out_dir.glob("exp2_head_*.csv"))[-1:]), None)
    head_df = pd.read_csv(head_csv) if head_csv and Path(head_csv).exists() else None
    plot(df, head_df, args.out_dir / f"{stem}.png")
    cfg = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "data_root": str(root),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": str(torch.__version__),
        "ultralytics": __import__("ultralytics").__version__,
        "test_classes": cls["test"],
        "train_images_used": used_all,
        "head_csv_in_plot": str(head_csv) if head_df is not None else None,
        "accuracy_ci95": {f"n{r['shots']}_r{r['repeat']}": r["accuracy_ci95"] for r in rows},
        "note": "검증 없이 고정 epoch, last.pt. 평가는 등록 방식과 같은 600판의 문제 사진.",
    }
    (args.out_dir / f"{stem}.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(df.groupby("shots")[["accuracy_mean", "acc_6way_all_queries", "add_block_sec"]].mean())
    print(f"[saved] {args.out_dir / stem}.csv / .yaml / .png")


if __name__ == "__main__":
    main()
