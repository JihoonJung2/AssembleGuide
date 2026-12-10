"""트랙 1(웹캠 작업장) 헤드: 폰 D1 + Kaggle strict 20종 + 웹캠 기존 6종을 섞어 학습, 섞는 비율 고르기.

README 7.9. 지금 헤드(joint_strict, 12/4)는 폰 D1 + Kaggle 로만 학습 → 웹캠 쌍둥이 67%.
트랙 1 은 웹캠 전용이라 웹캠 기존 6종 크롭을 학습에 섞는다 (새 블록 R2x2S·B2x2S 는 절대 안 넣음).

후보 (학습 seed 0·1·2 마다)
  - r0          : 지금 헤드 그대로 (runs/heads/{백본}_joint_strict_s{seed}_261204_0737.pt, 다시 학습 안 함)
  - r{N}        : 웹캠 학습 놓기 크롭을 N 번 반복해 D1 쪽 데이터에 더함
  - r{N}aug     : 웹캠 원본 1묶음 + 증강 사본 N 묶음 (설정 head_train.webcam_mix.augment)
  - r0.5        : 웹캠 1묶음 + 폰 2묶음 (웹캠을 조금만: 블록 손실 중 웹캠 약 37%, 증강 없음)
  백본 2개(DINOv2·ResNet18) 각각. Kaggle 가중치 w·판 수는 지금 헤드가 백본·seed 마다 고른 값 그대로
  (12/4 결과 yaml 의 chosen) → 섞는 비율만 다름.
분할: 웹캠 기존 6종 놓기를 학습 / 검증으로 (splits/webcam_head_split_seed0.json, 놓기 단위).
검증(= 고르는 기준, 앱과 같은 최종 구성 gain + per_view, 색·면적 켬, 8종 중 고르기)
  - 기존 6종 등록: 웹캠 학습 놓기 가운데 크롭 전부 (앱 등록 파일처럼 현장 사진 여러 장)
  - 새 2종 등록: d1_fixed 놓기 K번 (splits/d1_fixed_trials_seed0.json, d1_fixed_eval.py 와 같은 목록)
  - 문제: 기존 6종 검증 놓기 + 새 2종 나머지 놓기 → 블록별 정답률 평균(acc_bal)
고르기·채택 규칙은 README 7.9 (결과 보기 전 고정).

    python experiments/exp2_recog/webcam_head.py [--device cuda]
    python experiments/exp2_recog/webcam_head.py --quick --out-dir runs/smoke   # 시험 실행
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from d1_fewshot import load_d1, score
from d1_fixed_eval import load_fixed_base, make_trials, read
from d1_head import embed_views, split_placements
from d1_head_joint import (
    D1Data,
    KaggleData,
    head_from,
    merge_same_part,
    select_kaggle,
    train_snapshots,
)

from assembleguide.common.design import load_blocks
from assembleguide.common.run_info import git_info, run_info, save_yaml, set_seed, timestamp
from assembleguide.recog.augment import augment_copies
from assembleguide.recog.backbone import BACKBONES, load_backbone
from assembleguide.recog.head import EmbeddingHead, load_head, save_head
from assembleguide.recog.recognizer import CropFeatures, Recognizer

FINAL = {"brightness_norm": "gain", "proto": "per_view", "use_color": True, "use_area": True}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--d1", type=Path, default=Path("data/d1"))
    p.add_argument("--fixed", type=Path, default=Path("data/d1_fixed"))
    p.add_argument("--fixed-base", type=Path, default=Path("data/d1_fixed_base"))
    p.add_argument("--kaggle-emb-dir", type=Path, default=Path("data/kaggle_emb"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument(
        "--base-tag", default="261204_0737", help="지금 헤드 실행 시각 (헤드 파일·chosen 읽기)"
    )
    p.add_argument("--base-results-dir", type=Path, default=Path("results"))
    p.add_argument("--base-heads-dir", type=Path, default=Path("runs/heads"))
    p.add_argument("--train-seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--repeats", nargs="+", type=float, default=None, help="기본: 설정 webcam_mix")
    p.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="분할·문제·Kaggle 종류·증강 (고정)")
    p.add_argument("--min-area-ratio", type=float, default=0.7)
    p.add_argument("--device", default="auto")
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--heads-dir", type=Path, default=Path("runs/heads"))
    p.add_argument("--quick", action="store_true", help="시험 실행: seed 0, 반복 1, 20판만")
    return p.parse_args()


def split_webcam(web: pd.DataFrame, base_ids: list[str], frac: float, args) -> dict:
    """웹캠 기존 6종 놓기 → 학습 / 검증 (놓기 단위, 검증 최소 3). 파일이 있으면 그대로."""
    path = args.splits_dir / f"webcam_head_split_seed{args.seed}.json"
    pls = {b: sorted(web[web.block_id == b].placement.unique()) for b in base_ids}
    meta = {"val_frac": frac, "placements": {b: len(v) for b, v in pls.items()}}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] == meta:
            return saved
        raise ValueError(f"{path} 는 다른 조건으로 만든 분할. 덮어쓰지 않음")
    rng = random.Random(args.seed)
    split = {"meta": meta, "train": {}, "val": {}}
    for b, v in pls.items():
        v = v[:]
        rng.shuffle(v)
        n_val = max(3, round(len(v) * frac))
        split["val"][b], split["train"][b] = sorted(v[:n_val]), sorted(v[n_val:])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1), encoding="utf-8")
    print(f"[split] 새로 만듦 → {path}")
    return split


@torch.no_grad()
def with_head(feats: CropFeatures, head: EmbeddingHead | None) -> CropFeatures:
    """백본 특징(헤드 전)에 헤드를 씌운다. (N, D) 와 (N, V, D) 둘 다."""
    if head is None:
        return feats
    e = torch.from_numpy(feats.emb)
    out = head(e.reshape(-1, e.shape[-1])).reshape(*e.shape[:-1], -1).numpy()
    return CropFeatures(out, feats.hue, feats.log_area)


def evaluate_webcam(rec, fq, fr, web, split, trials, new_ids, base_ids, shots) -> list[dict]:
    """검증 점수: 기존 6종 = 웹캠 학습 놓기로 등록, 새 2종 = K 놓기 등록. trial 별 지표."""
    mid = web.is_mid.to_numpy()
    base_bank = {
        b: fr.take(np.flatnonzero(web.placement.isin(split["train"][b]).to_numpy() & mid))
        for b in base_ids
    }
    val_pl = {p for b in base_ids for p in split["val"][b]}
    rows = []
    for k in shots:
        for t, trial in enumerate(trials[str(k)]):
            rec.bank = dict(base_bank)
            for b in new_ids:
                idx = np.flatnonzero(web.placement.isin(trial[b]).to_numpy() & mid)
                rec.register_features(b, fr.take(idx))
            sup = {p for b in new_ids for p in trial[b]}
            is_q = web.placement.isin(val_pl) | (
                web.block_id.isin(new_ids) & ~web.placement.isin(sup)
            )
            q = web[is_q].copy()
            q["pred"] = [p.block_id for p in rec.predict_features(fq.take(q.index.tolist()))]
            rows.append({"shots": k, "trial": t, **score(q, set(new_ids))})
    return rows


def main() -> None:
    args = parse_args()
    git0, stamp = git_info(), timestamp()
    set_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = args.device
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["recog"]
    hp = dict(base["head_train"])
    mix = hp["webcam_mix"]
    repeats = args.repeats or mix["repeats"]
    seeds = args.train_seeds
    if args.quick:
        seeds, repeats = [0], args.repeats or [1]
    blocks = load_blocks()
    new_ids = sorted(b for b, i in blocks.items() if i["role"] == "new")
    base_ids = sorted(b for b, i in blocks.items() if i["role"] == "base")

    # ── 데이터 ──
    phone = load_d1(args.d1)
    d1_split = split_placements(phone, set(base_ids), hp["train_frac"], args)
    train_pl = {p for v in d1_split["train"].values() for p in v}
    phone = phone[phone.placement.isin(train_pl)].reset_index(drop=True)
    assert not set(phone.block_id) & set(new_ids), "새 블록이 헤드 학습에 섞임"
    fixed = load_d1(args.fixed)
    trials = make_trials(fixed, new_ids, args)  # d1_fixed_eval.py 와 같은 새 블록 등록 목록
    web = pd.concat([fixed, load_fixed_base(args, blocks)]).reset_index(drop=True)
    split = split_webcam(web[web.block_id.isin(base_ids)], base_ids, mix["val_frac"], args)
    web_train = web[web.placement.isin({p for v in split["train"].values() for p in v})]
    web_train = web_train.reset_index(drop=True)
    assert set(web_train.block_id) == set(base_ids), "웹캠 학습 크롭은 기존 6종만"
    print("웹캠 학습 놓기:", {b: len(v) for b, v in split["train"].items()})
    print("웹캠 검증 놓기:", {b: len(v) for b, v in split["val"].items()})
    print("웹캠 학습 크롭:", web_train.groupby("block_id").size().to_dict())

    cands = [("r0", 0, False)] + [
        (f"r{r:g}{a}", r, a == "aug")
        for r in repeats
        for a in ("", "aug")
        if r >= 1 or not a  # 1 미만(폰 쪽 반복)은 증강 없이만
    ]
    rows, weights, chosen, kaggle_cls = [], {}, {}, {}
    for bb in args.backbones:  # ── 백본마다: 임베딩 1번 → 후보 학습·평가 ──
        model = load_backbone(bb, "cpu")[0]
        t0 = time.perf_counter()
        phone_emb = embed_views(model, read(phone.abs_path.tolist()), hp["views"], base["img_size"])
        crops_wt = read(web_train.abs_path.tolist())
        web_emb = embed_views(model, crops_wt, hp["views"], base["img_size"])
        n_aug = int(max(repeats))
        aug_cfg = mix["augment"]
        aug_emb = [
            embed_views(model, c, hp["views"], base["img_size"])
            for c in augment_copies(crops_wt, n_aug, aug_cfg, args.seed)
        ]
        print(f"[임베딩] 폰 {len(phone)} / 웹캠 {len(web_train)} × (1 + 증강 {n_aug})"
              f"  {time.perf_counter() - t0:.0f}s")  # fmt: skip
        plain = Recognizer({**base, **FINAL, "backbone": bb, "use_head": False}, "cpu", model=model)
        t0 = time.perf_counter()
        crops_web = read(web.abs_path.tolist())
        fq = plain.features(crops_web, web.area_mm2.tolist())
        fr = plain.features(crops_web, web.area_mm2.tolist(), base["register_views"])
        print(f"[임베딩] 웹캠 평가 크롭 {len(web)}  {time.perf_counter() - t0:.0f}s")

        z = np.load(args.kaggle_emb_dir / f"kaggle_emb_{bb}.npz")
        all_lab = merge_same_part(z["labels"])
        cls = select_kaggle(sorted(set(all_lab.tolist())), "strict", hp, args.seed)
        mask = np.isin(all_lab, cls)
        kaggle_cls[bb] = cls
        kag = KaggleData(torch.from_numpy(z["emb"][mask].astype(np.float32)).to(dev), all_lab[mask])

        for s in seeds:
            base_yaml = args.base_results_dir / f"exp2_d1_head_joint_s{s}_{args.base_tag}.yaml"
            ch = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))["chosen"][bb]["joint_strict"]
            chosen[f"{bb}_s{s}"] = ch
            ep = 20 if args.quick else ch["episodes"]
            for name, r, aug in cands:
                t0 = time.perf_counter()
                if r == 0:
                    path = args.base_heads_dir / f"{bb}_joint_strict_s{s}_{args.base_tag}.pt"
                    head = load_head(path)
                else:
                    # r >= 1: 웹캠 r 묶음 (aug 면 원본 1 + 증강 r). r < 1: 웹캠 1 묶음 + 폰 1/r 묶음
                    n_ph = 1 if r >= 1 else round(1 / r)
                    n_web = 1 if (aug or r < 1) else int(r)
                    parts = [web_emb] * n_web + (aug_emb[: int(r)] if aug else [])
                    emb = torch.cat([phone_emb] * n_ph + parts)
                    labels = phone.block_id.tolist() * n_ph + web_train.block_id.tolist() * len(
                        parts
                    )
                    pls = phone.placement.tolist() * n_ph + web_train.placement.tolist() * len(
                        parts
                    )
                    d1 = D1Data(emb.to(dev), labels, pls)
                    snaps, _ = train_snapshots(d1, kag, ch["w"], hp, [ep], s, dev)
                    head = head_from(snaps[ep], phone_emb.shape[-1], hp)
                    path = args.heads_dir / f"{bb}_webmix_{name}_s{s}_{stamp}.pt"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    save_head(head, phone_emb.shape[-1], hp, path)
                weights[f"{bb}_{name}_s{s}"] = path
                rec = Recognizer({**base, **FINAL, "backbone": bb, "use_head": False}, "cpu", model)
                ev = evaluate_webcam(
                    rec, with_head(fq, head), with_head(fr, head), web, split, trials,
                    new_ids, base_ids, args.shots,
                )  # fmt: skip
                rows += [{"backbone": bb, "cand": name, "train_seed": s, **e} for e in ev]
                k5 = [e for e in ev if e["shots"] == max(args.shots)]
                print(f"  {bb} s{s} {name:8s} acc_bal K={max(args.shots)}"
                      f" {np.mean([e['acc_bal_single'] for e in k5]):.3f}"
                      f"  ({time.perf_counter() - t0:.0f}s)")  # fmt: skip

    # ── 저장·요약 ──
    res = pd.DataFrame(rows)
    metrics = [c for c in res.columns if c.startswith(("acc_", "recall_")) or "->" in c]
    by_seed = res.groupby(["backbone", "cand", "train_seed", "shots"], sort=False)[metrics].mean()
    summ = by_seed.groupby(["backbone", "cand", "shots"], sort=False).agg(["mean", "std"])
    summ = summ.round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    new_cols = [f"recall_{b}" for b in new_ids]
    by_seed = by_seed.reset_index()
    by_seed["acc_new_bal"] = by_seed[new_cols].mean(axis=1)
    k = max(args.shots)
    tab = (
        by_seed[by_seed.shots == k]
        .groupby(["backbone", "cand"], sort=False)[
            ["acc_bal_single", "acc_new_bal", *[f"recall_{b}" for b in base_ids + new_ids]]
        ]
        .mean()
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"exp2_webcam_head_{stamp}"
    res.to_csv(out.with_suffix(".csv"), index=False)
    summ.to_csv(f"{out}_summary.csv", index=False)
    info = run_info(
        args,
        data={
            "d1_meta": args.d1 / "meta.csv",
            "d1_fixed": args.fixed,
            "d1_fixed_base": args.fixed_base,
            "webcam_split": args.splits_dir / f"webcam_head_split_seed{args.seed}.json",
        },
        weights=weights,
        git=git0,
    )
    info |= {"head_train": hp, "chosen_from_base": chosen, "kaggle_classes": kaggle_cls}
    save_yaml(out.with_suffix(".yaml"), info)
    print(f"\n웹캠 검증, K={k}, 학습 seed 평균 (%)")
    print((tab * 100).round(1).to_string())
    print(f"[saved] {out}.csv / _summary.csv / .yaml")


if __name__ == "__main__":
    main()
