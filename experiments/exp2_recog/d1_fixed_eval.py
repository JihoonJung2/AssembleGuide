"""실험 2 깨끗한 시험지: 노출 고정 웹캠 재촬영(data/d1_fixed)으로 최종 구성을 한 번 확인.

D1(휴대폰)은 블록마다 영상을 따로 찍어 자동 노출 차이가 있었다 (트러블슈팅 18).
12/8 웹캠(노출·화이트밸런스 고정)으로 R2x2 R2x2S B2x2 B2x2S 를 놓기 12번씩 다시 찍었다.
12/9 첫 실행 뒤 역할 변경: 시험지 → 증강 헤드 채택 판정용 검증 데이터 (README 7.8 규칙 4).
최종 웹캠 성능은 조명 개선 후 새로 찍는 시험지로 낸다.
  --head-path 로 다른 헤드, --methods 로 방법 일부만.

등록 (앱과 같음)
  기존 6종: D1(휴대폰) 헤드 학습용 놓기 크롭 (scripts/build_registry.py 와 같은 크롭)
  새 2종 : d1_fixed(웹캠) 놓기 K번의 가운데 크롭 → 등록 (현장 카메라로 등록)
시험: d1_fixed 4종의 나머지 놓기 (R2x2·B2x2 는 놓기 전부 = 기존 블록이 웹캠에서도 맞는지)
방법: 최종 구성(밝기 정규화 gain + 회전별 대표값 per_view) / 정규화 끔 / 평균 대표값
     (12/5 D1 에서 정한 두 선택이 깨끗한 시험지에서도 맞는지 보려는 비교. 여기서 다시 고르지 않음)

    python experiments/exp2_recog/d1_fixed_eval.py [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from d1_fewshot import load_d1, score

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.recognizer import Recognizer

METHODS = {  # 이름: recog 설정 덮어쓰기
    "final(gain+per_view)": {"brightness_norm": "gain", "proto": "per_view"},
    "no_bn(none+per_view)": {"brightness_norm": "none", "proto": "per_view"},
    "mean_proto(gain+mean)": {"brightness_norm": "gain", "proto": "mean"},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--fixed", type=Path, default=Path("data/d1_fixed"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--split", type=Path, default=Path("splits/d1_head_split_seed0.json"))
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--head-path", default=None, help="다른 헤드로 (기본: 설정 recog.head_path)")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    return p.parse_args()


def read(paths: list[str]) -> list[np.ndarray]:
    """한글 경로도 읽히게."""
    return [cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR) for p in paths]


def make_trials(df: pd.DataFrame, new_ids: list[str], args) -> dict:
    """K 별·trial 별 새 블록 등록 놓기. 파일이 있으면 그대로 (다시 돌려도 같은 문제)."""
    path = args.splits_dir / f"d1_fixed_trials_seed{args.seed}.json"
    pls = {b: sorted(df[df.block_id == b].placement.unique()) for b in new_ids}
    meta = {"trials": args.trials, "placements": {b: len(v) for b, v in pls.items()}}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta and all(str(k) in saved["shots"] for k in args.shots):
            return saved["shots"]
        raise ValueError(f"{path} 는 다른 조건으로 만든 문제 목록. 덮어쓰지 않음")
    rng = random.Random(args.seed)
    shots = {
        str(k): [{b: sorted(rng.sample(v, k)) for b, v in pls.items()} for _ in range(args.trials)]
        for k in args.shots
    }
    path.write_text(json.dumps({"meta": meta, "shots": shots}, indent=1), encoding="utf-8")
    print(f"[split] 새로 만듦 → {path}")
    return shots


def main() -> None:
    args = parse_args()
    git0, stamp = git_info(), timestamp()
    set_seed(args.seed)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    if args.head_path:
        cfg["head_path"] = args.head_path
    blocks = load_blocks()
    new_ids = sorted(b for b, i in blocks.items() if i["role"] == "new")
    base_ids = sorted(b for b, i in blocks.items() if i["role"] == "base")

    phone = load_d1(args.d1)
    train = json.loads(args.split.read_text(encoding="utf-8"))["train"]
    phone = phone[phone.placement.isin({p for b in base_ids for p in train[b]})].reset_index(
        drop=True
    )
    web = load_d1(args.fixed)
    assert set(web.block_id) >= set(new_ids), "d1_fixed 에 새 블록이 없음"
    trials = make_trials(web, new_ids, args)
    crops_base, crops_web = read(phone.abs_path.tolist()), read(web.abs_path.tolist())
    print("기존 등록(휴대폰):", phone.groupby("block_id").size().to_dict())
    print("웹캠 놓기:", web.groupby("block_id").placement.nunique().to_dict())

    rows, feats, model = [], {}, None
    for name, over in ((m, METHODS[m]) for m in args.methods):
        rec = Recognizer({**cfg, **over}, "cpu", model=model)
        model = rec.model
        bn, views = over["brightness_norm"], cfg["register_views"]
        if bn not in feats:  # 특징은 정규화마다 한 번 (대표값 방식은 인식 때만 다름)
            t0 = time.perf_counter()
            fb = rec.features(crops_base, phone.area_mm2.tolist(), views)
            fq = rec.features(crops_web, web.area_mm2.tolist())
            fr = rec.features(crops_web, web.area_mm2.tolist(), views)
            feats[bn] = (fb, fq, fr)
            print(f"  [정규화 {bn}] 특징 {time.perf_counter() - t0:.0f}s")
        fb, fq, fr = feats[bn]
        base_bank = {b: fb.take(phone.index[phone.block_id == b].tolist()) for b in base_ids}
        for k in args.shots:
            for t, trial in enumerate(trials[str(k)]):
                rec.bank = dict(base_bank)
                sup = {p for b in new_ids for p in trial[b]}
                for b in new_ids:
                    idx = web.index[web.placement.isin(trial[b]) & web.is_mid].tolist()
                    rec.register_features(b, fr.take(idx))
                q = web[~web.placement.isin(sup)].copy()
                q["pred"] = [p.block_id for p in rec.predict_features(fq.take(q.index.tolist()))]
                m = score(q, set(new_ids))
                rows.append({"method": name, "shots": k, "trial": t, **m})
        print(f"  {name} 끝")

    res = pd.DataFrame(rows)
    metrics = [c for c in res.columns if c.startswith(("acc_", "recall_")) or "->" in c]
    summ = res.groupby(["method", "shots"], sort=False)[metrics].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"exp2_d1_fixed_{stamp}"
    res.to_csv(out.with_suffix(".csv"), index=False)
    summ.to_csv(f"{out}_summary.csv", index=False)
    head = cfg["head_path"].format(backbone=cfg["backbone"])
    info = run_info(
        args,
        data={"d1_meta": args.d1 / "meta.csv", "d1_fixed": args.fixed},
        weights={"head": head},
        git=git0,
    )
    info["methods"] = METHODS
    save_yaml(out.with_suffix(".yaml"), info)

    show = ["acc_new_single", "acc_base_single", "recall_R2x2", "recall_R2x2S"]
    show += ["recall_B2x2", "recall_B2x2S"]
    tab = summ.set_index(["method", "shots"])[[f"{c}_mean" for c in show]] * 100
    tab.columns = ["새", "기존(R2x2·B2x2)", "R2x2", "R2x2S", "B2x2", "B2x2S"]
    print(tab.round(1).to_string())
    print(f"[saved] {out}.csv / _summary.csv / .yaml")


if __name__ == "__main__":
    main()
