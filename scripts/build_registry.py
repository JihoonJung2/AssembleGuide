"""기존 6종 미리 등록 파일 만들기 (앱이 켜질 때 load_registry 로 바로 읽음).

현장 시나리오: 기존 부품은 미리 등록해 두고, 신규 부품만 현장에서 사진 몇 장으로 register().
새 블록(blocks.yaml 의 role: new)은 절대 넣지 않는다.

장치 지정 안 함 (12/6 방식): D1 기존 블록 헤드 학습용 놓기(splits/d1_head_split_seed0.json train) 크롭 전부.
실험 2 현장형 평가(experiments/exp2_recog/d1_incremental.py 의 base_full)와 같다.

    python scripts/build_registry.py                       # 설정 recog.backbone 하나
    python scripts/build_registry.py --backbones dinov2_vits14 resnet18

장치 지정 (12/10, 트랙별): configs/device_{장치}.yaml 의 recog(백본·헤드)와 device.registry_source(크롭).

    python scripts/build_registry.py --device webcam       # 웹캠 크롭 → base6_resnet18_webcam.npz
    python scripts/build_registry.py --device phone        # 폰 D1 크롭 → base6_resnet18_phone.npz

출력: recog.registry_path (+ 같은 이름 .yaml: 블록별 크롭 수, 설정 태그, git·데이터 지문)
설정(밝기 정규화·회전 보기·헤드)을 바꾸면 다시 만들어야 한다 (load_registry 가 다르면 에러).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from assembleguide.common.config import load_config
from assembleguide.common.design import STUD_MM, load_blocks
from assembleguide.common.run_info import file_md5, git_info, run_info, save_yaml
from assembleguide.recog.recognizer import Recognizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"), help="장치 지정 안 할 때만")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--split", type=Path, default=Path("splits/d1_head_split_seed0.json"))
    p.add_argument("--backbones", nargs="+", default=None, help="기본: 설정 recog.backbone")
    p.add_argument("--device", default=None, help="장치 설정 이름 (webcam / phone)")
    return p.parse_args()


def read_meta(d: Path) -> pd.DataFrame:
    """크롭 폴더 meta.csv → 행 목록 (+ 절대 경로, 놓기 안 가운데 프레임 표시)."""
    df = pd.read_csv(d / "meta.csv")
    df["abs_path"] = [str(d.parent / p) for p in df.path]
    df = df.sort_values(["block_id", "placement", "frame"]).reset_index(drop=True)
    k = df.groupby(["block_id", "placement"]).cumcount()
    n = k.groupby([df.block_id, df.placement]).transform("max")
    df["is_mid"] = k == n // 2  # experiments/exp2_recog/d1_fewshot.load_d1 과 같은 규칙
    return df


def select_crops(src: dict, base_ids: list[str], blocks: dict) -> tuple[pd.DataFrame, dict]:
    """registry_source 설정대로 기존 블록 등록 크롭 고르기 → (크롭 표, 데이터 지문용 경로)."""
    parts = []
    for d in src["dirs"]:
        part = read_meta(Path(d))
        ratio_min = (src.get("min_area_ratio") or {}).get(d)
        if ratio_min:  # 판 밖에 걸친 놓기 제외 (놓기별 면적 중앙값 / 블록 규격 면적)
            nominal = part.block_id.map(lambda b: blocks[b]["w"] * blocks[b]["h"] * STUD_MM**2)
            ratio = part.groupby(["block_id", "placement"]).area_mm2.transform("median") / nominal
            part = part[ratio >= ratio_min]
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    train = json.loads(Path(src["split"]).read_text(encoding="utf-8"))["train"]
    keep = df.apply(lambda r: r.block_id in base_ids and r.placement in train[r.block_id], axis=1)
    df = df[keep]
    if src.get("frames", "all") == "mid":
        df = df[df.is_mid]
    want = {b: len(train[b]) for b in base_ids}
    got = df.groupby("block_id").placement.nunique().to_dict()
    assert got == want, f"분할 목록의 놓기가 크롭에 다 없음: {got} vs {want}"
    data = {f"meta_{Path(d).name}": Path(d) / "meta.csv" for d in src["dirs"]}
    data["split"] = Path(src["split"])
    return df, data


def main() -> None:
    args = parse_args()
    git0 = git_info()
    full = load_config(args.config, args.device)
    cfg = full["recog"]
    blocks = load_blocks()
    base_ids = sorted(b for b, info in blocks.items() if info["role"] == "base")
    if args.device:
        df, data = select_crops(full["device"]["registry_source"], base_ids, blocks)
    else:
        train = json.loads(args.split.read_text(encoding="utf-8"))["train"]
        df = read_meta(args.d1)
        df = df[
            df.block_id.isin(base_ids) & df.placement.isin({p for b in base_ids for p in train[b]})
        ]
        data = {"d1_meta": args.d1 / "meta.csv", "split": args.split}
    assert not set(df.block_id) - set(base_ids), "새 블록이 등록 파일에 섞임"
    n_crops = df.groupby("block_id").size().to_dict()
    assert set(n_crops) == set(base_ids), f"크롭 없는 기존 블록: {set(base_ids) - set(n_crops)}"
    print("기존 블록 등록 크롭:", n_crops)

    for bb in args.backbones or [cfg["backbone"]]:
        rec = Recognizer({**cfg, "backbone": bb}, "cpu")
        t0 = time.perf_counter()
        for b, g in df.groupby("block_id"):
            crops = [cv2.imdecode(np.fromfile(p, np.uint8), 1) for p in g.abs_path]
            rec.register(b, crops, g.area_mm2.tolist())
        sec = time.perf_counter() - t0
        out = Path(rec.cfg["registry_path"].format(backbone=bb))
        rec.save_registry(out)
        info = run_info(args, data=data, git=git0)
        info["registry"] = {
            "path": str(out),
            "md5": file_md5(out),
            "tag": rec._tag(),
            "device": args.device,
            "blocks": n_crops,
            "register_sec": round(sec, 1),
        }
        save_yaml(out.with_suffix(".yaml"), info)
        print(f"[saved] {out} ({sec:.0f}s) tag={rec._tag()}")


if __name__ == "__main__":
    main()
