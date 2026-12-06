"""기존 6종 미리 등록 파일 만들기 (앱이 켜질 때 load_registry 로 바로 읽음).

현장 시나리오: 기존 부품은 미리 등록해 두고, 신규 부품만 현장에서 사진 몇 장으로 register().
실험 2 현장형 평가(experiments/exp2_recog/d1_incremental.py 의 base_full)와 같은 크롭을 쓴다:
D1 기존 블록 중 헤드 학습용 놓기(splits/d1_head_split_seed0.json 의 train) 크롭 전부 + 실측 면적.
새 블록(blocks.yaml 의 role: new)은 절대 넣지 않는다.

    python scripts/build_registry.py                       # 설정 recog.backbone 하나
    python scripts/build_registry.py --backbones dinov2_vits14 resnet18

출력: data/registry/base6_{backbone}.npz
      + 같은 이름 .yaml (블록별 크롭 수, 설정 태그, git·데이터 지문)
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
import yaml

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import file_md5, git_info, run_info, save_yaml
from assembleguide.recog.recognizer import Recognizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--split", type=Path, default=Path("splits/d1_head_split_seed0.json"))
    p.add_argument("--backbones", nargs="+", default=None, help="기본: 설정 recog.backbone")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    git0 = git_info()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    base_ids = sorted(b for b, info in load_blocks().items() if info["role"] == "base")
    train = json.loads(args.split.read_text(encoding="utf-8"))["train"]
    df = pd.read_csv(args.d1 / "meta.csv")
    df = df[df.block_id.isin(base_ids) & df.placement.isin({p for b in base_ids for p in train[b]})]
    df = df.sort_values(["block_id", "placement", "frame"])
    n_crops = df.groupby("block_id").size().to_dict()
    assert set(n_crops) == set(base_ids), f"크롭 없는 기존 블록: {set(base_ids) - set(n_crops)}"
    print("기존 블록 등록 크롭:", n_crops)

    for bb in args.backbones or [cfg["backbone"]]:
        rec = Recognizer.from_config(args.config, backbone=bb)
        t0 = time.perf_counter()
        for b, g in df.groupby("block_id"):
            crops = [cv2.imdecode(np.fromfile(args.d1.parent / p, np.uint8), 1) for p in g.path]
            rec.register(b, crops, g.area_mm2.tolist())
        sec = time.perf_counter() - t0
        out = Path(rec.cfg["registry_path"].format(backbone=bb))
        rec.save_registry(out)
        info = run_info(args, data={"d1_meta": args.d1 / "meta.csv", "split": args.split}, git=git0)
        info["registry"] = {
            "path": str(out),
            "md5": file_md5(out),
            "tag": rec._tag(),
            "blocks": n_crops,
            "register_sec": round(sec, 1),
        }
        save_yaml(out.with_suffix(".yaml"), info)
        print(f"[saved] {out} ({sec:.0f}s) tag={rec._tag()}")


if __name__ == "__main__":
    main()
