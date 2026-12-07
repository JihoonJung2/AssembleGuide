"""실험 2 baseline: D1 현장형 YOLO 재학습 vs 우리 등록 방식.

우리 현장형 평가(d1_incremental.py)와 같은 조건·같은 시험 문제로 YOLO11n-cls 를 잰다.
  A. 추가 전: 기존 6종만으로 학습 (방식마다 1번) → 새 블록 넣기 전 기존 정확도
  B. 추가 후: 기존 6 + 새 2종(K장)으로 다시 학습 (방식 × K × trial) → 넣은 후 기존·새·블록별 평균
  학습 사진: 기존 = 헤드 학습용 놓기 크롭 전부(우리 기존 등록과 같은 사진),
             새 = trial 의 K 놓기 가운데 크롭(우리 새 블록 등록과 같은 사진)
  방식: full = 전체 미세조정 / fc = 0~9층(백본) 고정, 분류 블록만 학습 (recog.yolo.freeze_fc)
  매번 ImageNet 사전학습 모델(recog.yolo.model)에서 새로 시작, 검증 없이 고정 epoch, last.pt
  채점: d1_fewshot.score (우리 방식과 같은 코드)

--register-time: 우리 방식의 "새 블록 2종 K장 등록" 시간도 잰다 (노트북 CPU 비교용)

    # Kaggle GPU: A + B 전부 (kaggle/exp2_d1_yolo)
    python experiments/exp2_recog/d1_yolo.py
    # 노트북 CPU: 새 블록 추가 시간 (trial 0 만) + 우리 등록 시간
    python experiments/exp2_recog/d1_yolo.py --trial-ids 0 --skip-before --register-time \\
        --device cpu
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from d1_fewshot import load_d1, score
from d1_head import make_trials, split_placements

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import (
    file_md5,
    git_info,
    run_info,
    save_yaml,
    set_seed,
    timestamp,
)
from assembleguide.recog.recognizer import Recognizer

VARIANTS = ("full", "fc")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5], help="새 블록 사진 수 K")
    p.add_argument("--trials", type=int, default=20, help="trial 파일 설정 (d1_head 와 같아야 함)")
    p.add_argument("--trial-ids", nargs="+", type=int, default=None, help="돌릴 trial (기본 전부)")
    p.add_argument(
        "--variants",
        nargs="*",
        default=list(VARIANTS),
        choices=VARIANTS,
        help="YOLO 방식. 값 없이 --variants 만 주면 YOLO 학습 안 함 (등록 시간만 잴 때)",
    )
    p.add_argument("--skip-before", action="store_true", help="A(추가 전) 학습 생략")
    p.add_argument("--register-time", action="store_true", help="우리 등록 시간도 잼")
    p.add_argument("--epochs", type=int, default=None, help="없으면 설정값 (시험 실행용)")
    p.add_argument("--device", default="auto", help="auto / cpu / 0(GPU)")
    p.add_argument("--seed", type=int, default=0, help="분할·trial 파일 (d1_head 와 같음)")
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument(
        "--work-dir", type=Path, default=Path("runs/yolo_d1"), help="학습 폴더 (git 제외)"
    )
    return p.parse_args()


def link_or_copy(src: Path, dst: Path) -> None:
    """심볼릭 링크 (안 되면 복사)."""
    try:
        os.symlink(Path(src).resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def make_data_dir(root: Path, files: dict[str, list[str]]) -> Path:
    """{블록: 사진 경로} → Ultralytics 분류 폴더 (train/블록/사진, val 은 train 복사본).

    val 은 형식상 필요할 뿐 학습 중 검증은 끈다 → 시험 사진이 학습·모델 선택에 안 섞인다.
    """
    shutil.rmtree(root, ignore_errors=True)
    for b, paths in files.items():
        d = root / "train" / b
        d.mkdir(parents=True)
        for p in paths:
            link_or_copy(Path(p), d / Path(p).name)
    shutil.copytree(root / "train", root / "val", symlinks=True)
    return root


def train_yolo(data_dir: Path, name: str, variant: str, ycfg: dict, args, seed: int):
    """사전학습 모델에서 새로 학습 → (last.pt 를 불러온 모델, 학습 초, 가중치 경로)."""
    from ultralytics import YOLO, settings

    # Ultralytics 는 MLflow 가 깔려 있으면 학습마다 자동 기록한다
    # → 우리 실험 기록(mlflow.db)에 섞이지 않게 끔
    settings.update({"mlflow": False})
    n_img = sum(1 for _ in (data_dir / "train").rglob("*.jpg"))
    model = YOLO(ycfg["model"])
    t0 = time.perf_counter()
    model.train(
        data=str(data_dir.resolve()),
        epochs=args.epochs or ycfg["epochs"],
        imgsz=ycfg["imgsz"],
        batch=min(ycfg["batch"], n_img),
        freeze=ycfg["freeze_fc"] if variant == "fc" else None,
        seed=seed,
        deterministic=True,
        val=False,
        device=args.device,
        project=str(args.work_dir.resolve() / "train"),
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    sec = time.perf_counter() - t0
    last = Path(model.trainer.save_dir) / "weights" / "last.pt"
    return YOLO(str(last)), sec, last


@torch.no_grad()
def predict(model, paths: list[str], ycfg: dict, device) -> list[str]:
    """크롭 경로 → 예측 블록 ID."""
    out = []
    for i in range(0, len(paths), 256):
        res = model.predict(
            paths[i : i + 256], imgsz=ycfg["imgsz"], batch=64, verbose=False, device=device
        )
        out += [model.names[int(r.probs.top1)] for r in res]
    return out


def register_time(df_eval, trials, new_ids, base_cfg, k_list, tid) -> list[dict]:
    """우리 방식: 새 블록 2종을 K장씩 등록하는 시간 (특징 계산 포함, 중앙값)."""
    rows = []
    cases = [
        ("dinov2_vits14_joint_strict+color_area", {"backbone": "dinov2_vits14", "use_head": True}),
        ("resnet18_proto+color_area", {"backbone": "resnet18", "use_head": False}),
    ]
    views = int(base_cfg.get("register_views", 1))
    for name0, over in cases:
        name = name0 if views == 1 else f"{name0}+rot{views}"  # d1_incremental 과 같은 이름
        rec = Recognizer({**base_cfg, **over, "use_color": True, "use_area": True}, "cpu")
        for k in k_list:
            tr = trials[str(k)][tid]
            sel = {
                b: df_eval[df_eval.placement.isin(tr[b]) & df_eval.is_mid] for b in sorted(new_ids)
            }
            imgs = {b: [cv2.imread(p) for p in g.abs_path] for b, g in sel.items()}
            areas = {b: g.area_mm2.tolist() for b, g in sel.items()}
            times = []
            for rep in range(13):  # 앞 3번은 준비 운동
                t0 = time.perf_counter()
                for b in sorted(new_ids):
                    rec.register(b, imgs[b], areas[b])
                if rep >= 3:
                    times.append(time.perf_counter() - t0)
            rows.append(
                {
                    "method": name,
                    "condition": "register",
                    "shots": k,
                    "trial": tid,
                    "add_sec": round(statistics.median(times), 4),
                }
            )
            print(f"  [등록 시간] {name} K={k}: {rows[-1]['add_sec']:.3f}s")
    return rows


def main() -> None:
    args = parse_args()
    git0 = git_info()
    stamp = timestamp()
    set_seed(args.seed)
    if args.device == "auto":
        args.device = "0" if torch.cuda.is_available() else "cpu"
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    ycfg = base["yolo"]
    blocks = load_blocks()
    new_ids = {b for b, info in blocks.items() if info["role"] == "new"}
    base_ids = {b for b, info in blocks.items() if info["role"] == "base"}

    df = load_d1(args.d1)
    split = split_placements(df, base_ids, base["head_train"]["train_frac"], args)
    train_pl = {p for v in split["train"].values() for p in v}
    df_train = df[df.placement.isin(train_pl)].reset_index(drop=True)
    df_eval = df[~df.placement.isin(train_pl)].reset_index(drop=True)
    assert not set(df_train.block_id) & new_ids, "새 블록이 기존 학습 사진에 섞임"
    trials = make_trials(df_eval, args)
    tids = args.trial_ids if args.trial_ids is not None else list(range(args.trials))
    base_files = {b: g.abs_path.tolist() for b, g in df_train.groupby("block_id")}
    eval_paths = df_eval.abs_path.tolist()
    print(f"device={args.device}  기존 학습 사진 {({b: len(v) for b, v in base_files.items()})}")
    print(f"trial {tids}, K {args.shots}, 방식 {args.variants}, 시험 크롭 {len(eval_paths)}장")

    rows: list[dict] = []
    weights: dict[str, Path] = {}

    def add_rows(method, cond, k, tid, preds, extra):
        sup_pl = {p for v in trials[str(k)][tid].values() for p in v}
        q = df_eval.assign(pred=preds)[~df_eval.placement.isin(sup_pl)]
        m = score(q, new_ids)
        if cond == "before":  # 새 블록을 모르는 모델 → 새·전체·블록별 평균은 의미 없음
            m = {
                k_: (
                    np.nan if k_.startswith(("acc_new", "acc_single", "acc_vote", "acc_bal")) else v
                )
                for k_, v in m.items()
            }
            m = {k_: v for k_, v in m.items() if not any(n in k_ for n in new_ids)}
        rows.append({"method": method, "condition": cond, "shots": k, "trial": tid, **extra, **m})

    t_all = time.perf_counter()
    for variant in args.variants:
        method = f"yolo_{variant}"
        if not args.skip_before:  # A. 추가 전 (기존 6종만, 1번)
            d = make_data_dir(args.work_dir / "data" / f"{variant}_before", base_files)
            model, sec, last = train_yolo(d, f"{variant}_before", variant, ycfg, args, args.seed)
            weights[f"{variant}_before"] = last
            preds = predict(model, eval_paths, ycfg, args.device)
            for k in args.shots:
                for tid in tids:
                    extra = {
                        "add_sec": round(sec, 1),
                        "n_train": sum(map(len, base_files.values())),
                    }
                    add_rows(method, "before", k, tid, preds, extra)
            print(f"[A] {method} 추가 전 학습 {sec:.0f}s")
        for k in args.shots:  # B. 추가 후 (기존 6 + 새 2 의 K장, trial 마다)
            for tid in tids:
                tr = trials[str(k)][tid]
                new_files = {
                    b: df_eval[df_eval.placement.isin(tr[b]) & df_eval.is_mid].abs_path.tolist()
                    for b in sorted(new_ids)
                }
                files = {**base_files, **new_files}
                name = f"{variant}_K{k}_t{tid}"
                d = make_data_dir(args.work_dir / "data" / name, files)
                model, sec, last = train_yolo(d, name, variant, ycfg, args, args.seed + tid)
                weights[name] = last
                preds = predict(model, eval_paths, ycfg, args.device)
                extra = {"add_sec": round(sec, 1), "n_train": sum(map(len, files.values()))}
                add_rows(method, "after", k, tid, preds, extra)
                r = rows[-1]
                print(
                    f"[B] {name}: 학습 {sec:.0f}s  기존 {r['acc_base_single']:.3f}"
                    f"  새 {r['acc_new_single']:.3f}  블록별 {r['acc_bal_single']:.3f}"
                    f"  (경과 {(time.perf_counter() - t_all) / 60:.0f}분)"
                )
    if args.register_time:
        rows += register_time(df_eval, trials, new_ids, base, args.shots, tids[0])

    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp2_d1_yolo_{stamp}"
    res.to_csv(args.out_dir / f"{stem}.csv", index=False)
    save_yaml(
        args.out_dir / f"{stem}.yaml",
        {
            **run_info(
                args,
                data={
                    "d1": args.d1,
                    "split": args.splits_dir / f"d1_head_split_seed{args.seed}.json",
                    "trials": args.splits_dir / f"d1_head_trials_seed{args.seed}.json",
                },
                weights={"pretrained": ycfg["model"]},
                git=git0,
            ),
            "yolo": {**ycfg, "epochs": args.epochs or ycfg["epochs"]},
            "trained_md5": {n: file_md5(p) for n, p in weights.items() if Path(p).exists()},
            "new_blocks": sorted(new_ids),
            "note": "before = 기존 6종만 학습한 모델(새·전체·블록별 평균 nan). after = 8종 재학습. "
            "add_sec = YOLO 학습 시간(새 블록 추가 시간, "
            "학습 끝의 Ultralytics 자동 검증 몇 초 포함) "
            "/ register = 우리 등록 시간. "
            "시험 문제는 d1_incremental 과 같음.",
        },
    )

    acc = res[res.condition.isin(["before", "after"])]
    if len(acc):
        g = acc.groupby(["method", "condition", "shots"])
        cols = ["acc_base_single", "acc_new_single", "acc_bal_single", "add_sec"]
        print("\n[평균] (%·초)\n", (g[cols].mean() * [100, 100, 100, 1]).round(1).to_string())
    mins = (time.perf_counter() - t_all) / 60
    print(f"[saved] {args.out_dir / stem}.csv / .yaml  (전체 {mins:.0f}분)")


if __name__ == "__main__":
    main()
