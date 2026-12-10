"""실험 2 깨끗한 시험지: 노출 고정 웹캠 재촬영(data/d1_fixed)으로 최종 구성을 한 번 확인.

D1(휴대폰)은 블록마다 영상을 따로 찍어 자동 노출 차이가 있었다 (트러블슈팅 18).
12/8 웹캠(노출·화이트밸런스 고정)으로 R2x2 R2x2S B2x2 B2x2S 를 놓기 12번씩 다시 찍었다.
12/9 첫 실행 뒤 역할 변경: 시험지 → 증강 헤드 채택 판정용 검증 데이터 (README 7.8 규칙 4).
최종 웹캠 성능은 조명 개선 후 새로 찍는 시험지로 낸다.
  --head-path 로 다른 헤드, --methods 로 방법 일부만.
  --base-register web: 기존 6종도 웹캠으로 등록 (현장 재등록, 학습 없음. 12/10 추가).
    R2x2·B2x2 = d1_fixed 놓기 K번(새 블록과 같은 방식, 나머지 놓기로 시험),
    나머지 4종 = d1_fixed_base 놓기 K번 (판 위에 다 올라간 놓기만, 면적비 >= 0.7).
    새 블록 등록 놓기는 phone 모드와 같은 목록 → 등록 카메라 효과만 비교.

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

from assembleguide.common.design import STUD_MM, load_blocks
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
    p.add_argument("--base-register", choices=["phone", "web"], default="phone")
    p.add_argument("--fixed-base", type=Path, default=Path("data/d1_fixed_base"))
    p.add_argument("--min-area-ratio", type=float, default=0.7)
    p.add_argument(
        "--all8",
        action="store_true",
        help="d1_fixed_base(웹캠 R2x4 B2x4 Y2x2 Y2x8)도 문제에 넣어 8종 전부 채점",
    )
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


def load_fixed_base(args, blocks: dict) -> pd.DataFrame:
    """웹캠 기존 4종 크롭 (판 위에 다 올라간 놓기만: 면적비 >= min_area_ratio)."""
    df = load_d1(args.fixed_base)
    nominal = df.block_id.map(lambda b: blocks[b]["w"] * blocks[b]["h"] * STUD_MM**2)
    ratio = df.groupby("placement").area_mm2.transform("median") / nominal
    return df[ratio >= args.min_area_ratio].reset_index(drop=True)


def make_base_trials(pls: dict[str, list[str]], args) -> dict:
    """웹캠 등록 모드: 기존 6종의 K 별·trial 별 등록 놓기. 파일이 있으면 그대로."""
    path = args.splits_dir / f"d1_fixed_webbase_trials_seed{args.seed}.json"
    meta = {"trials": args.trials, "placements": {b: len(v) for b, v in pls.items()}}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta and all(str(k) in saved["shots"] for k in args.shots):
            return saved["shots"]
        raise ValueError(f"{path} 는 다른 조건으로 만든 목록. 덮어쓰지 않음")
    rng = random.Random(args.seed + 1)  # 새 블록 목록(seed)과 다른 흐름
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
        cfg["head_hub"] = None  # 설정 md5 는 배포 헤드 전용 → 다른 헤드는 검사·다운로드 안 함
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
    if args.all8:  # 문제에 웹캠 기존 4종 추가 (웹캠 등록 모드면 등록한 놓기는 아래에서 빠짐)
        web = pd.concat([web, load_fixed_base(args, blocks)]).reset_index(drop=True)
    web_reg = args.base_register == "web"
    if web_reg:  # 기존 6종 등록 크롭 = 웹캠 (R2x2·B2x2 는 d1_fixed, 나머지는 d1_fixed_base)
        fb_df = load_fixed_base(args, blocks)
        fb_df = fb_df[fb_df.is_mid]
        in_fixed = sorted(set(base_ids) & set(web.block_id))
        phone = pd.concat(
            [fb_df[~fb_df.block_id.isin(in_fixed)], web[web.block_id.isin(in_fixed) & web.is_mid]]
        ).reset_index(drop=True)
        assert set(phone.block_id) == set(base_ids), f"웹캠 등록 블록 부족: {set(phone.block_id)}"
        base_pls = {b: sorted(g.placement.unique()) for b, g in phone.groupby("block_id")}
        base_trials = make_base_trials(base_pls, args)
    crops_base, crops_web = read(phone.abs_path.tolist()), read(web.abs_path.tolist())
    print(f"기존 등록({args.base_register}):", phone.groupby("block_id").size().to_dict())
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
                if web_reg:  # 기존 6종도 K 놓기만 등록, 그 놓기는 문제에서 뺌
                    bt = base_trials[str(k)][t]
                    rec.bank = {
                        b: fb.take(phone.index[phone.placement.isin(bt[b])].tolist())
                        for b in base_ids
                    }
                    sup |= {p for b in base_ids for p in bt[b]}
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
    out = (
        args.out_dir
        / f"exp2_d1_fixed_{'all8_' if args.all8 else ''}{'webreg_' if web_reg else ''}{stamp}"
    )
    res.to_csv(out.with_suffix(".csv"), index=False)
    summ.to_csv(f"{out}_summary.csv", index=False)
    head = cfg["head_path"].format(backbone=cfg["backbone"])
    info = run_info(
        args,
        data={
            "d1_meta": args.d1 / "meta.csv",
            "d1_fixed": args.fixed,
            **({"d1_fixed_base": args.fixed_base} if web_reg else {}),
        },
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
