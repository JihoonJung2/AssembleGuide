#!/usr/bin/env python3
"""AssembleGuide B: hold-out validation (rep 03) CSV-only offline pipeline.

Usage from the root of the locally cloned AssembleGuide repository:
    python -u scripts/batch_exp1_validation.py --only D01_P1_03
    python -u scripts/batch_exp1_validation.py

No evaluation GT or rep 04 test data are consumed. Parameters are frozen to
those already explored on development rep 01/02. No videos are copied/written.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

# Reuse the development motion extractor unchanged to preserve comparability.
from batch_exp1_dev_remaining import ROIS, count_csv, motion_csv

SESSIONS = tuple(f"D{d:02d}_P{p}_03" for d in (1, 2) for p in (1, 2, 3))


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        suffix=".csv",
        prefix=".tmp_",
        dir=path.parent,
        delete=False,
    ) as f:
        temp = Path(f.name)
        try:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def run(*args: str) -> None:
    print("  실행:", Path(args[1]).name if len(args) > 1 else args[0], flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True)


def process(root: Path, video_dir: Path, session: str) -> tuple[int, int, int, int]:
    video = video_dir / f"{session}_TOP.mp4"
    if not video.is_file():
        raise FileNotFoundError(f"영상 없음: {video}")

    container = root / "results/exp1/validation" / session
    prep = container / "preprocess"
    prep.mkdir(parents=True, exist_ok=True)
    hand = prep / f"{session}_TOP_hand_v2.csv"
    motion = prep / f"{session}_TOP_motion.csv"
    preview = prep / f"{session}_TOP_roi_preview.jpg"
    v3dir = container / "state_machine_v3"
    state = v3dir / "state_machine_frames.csv"
    requests = v3dir / "verify_requests.csv"
    fast = container / "fast_candidates.csv"
    v4dir = container / "v4_confirm"
    fused = v4dir / "fused_candidates.csv"
    v41dir = container / "v4_1_guard"
    guarded = v41dir / "candidates.csv"
    roi = ROIS[session.split("_")[0]]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"원본 영상 열기 실패: {video}")
    metadata_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if metadata_frames < 1:
        raise RuntimeError(f"영상 프레임 수 메타데이터가 잘못됐습니다: {video}")

    def validate_hand_count(actual_frames: int) -> None:
        # Some MP4 files report one more frame in CAP_PROP_FRAME_COUNT than
        # VideoCapture can actually decode. Trust the sequentially decoded CSV
        # only for this one-frame discrepancy; larger gaps remain errors.
        if actual_frames < 1 or abs(actual_frames - metadata_frames) > 1:
            raise RuntimeError(
                f"손 검출 프레임 수 불일치: 실제 {actual_frames} / "
                f"영상 메타데이터 {metadata_frames} (허용 오차 1프레임)"
            )
        if actual_frames != metadata_frames:
            print(
                f"  참고: MP4 메타데이터 {metadata_frames}프레임, "
                f"실제 디코딩 {actual_frames}프레임. "
                "움직임/상태 머신에서 일치 여부를 재확인합니다.",
                flush=True,
            )

    if hand.exists():
        hn = count_csv(hand, ("frame", "timestamp_ms", "hand_detected"))
        validate_hand_count(hn)
        print("  손 CSV 재사용", flush=True)
    else:
        print("  손 검출 중 (CSV만 생성)", flush=True)
        with tempfile.TemporaryDirectory(prefix=".hand_", dir=prep) as temp:
            run(str(root / "scripts/hand_detection_csv_only.py"), str(video), "--output-dir", temp)
            generated = Path(temp) / hand.name
            hn = count_csv(generated, ("frame", "timestamp_ms", "hand_detected"))
            validate_hand_count(hn)
            os.replace(generated, hand)

    # The actual number of decodable frames, not potentially inaccurate MP4
    # metadata, is the reference for all subsequent CSV comparisons.
    nframes = hn

    if motion.exists():
        mn = count_csv(motion, ("frame", "timestamp_ms", "motion_active"))
        if mn != nframes:
            raise RuntimeError(f"움직임/손 프레임 수 불일치: {motion} ({mn}/{nframes})")
        print("  움직임 CSV 재사용", flush=True)
    else:
        print("  움직임 검출 중 (CSV + ROI JPG만 생성)", flush=True)
        mn = motion_csv(video, roi, motion, preview)
    if hn != mn:
        raise RuntimeError(f"손/움직임 프레임 수 불일치: {hn} vs {mn}")

    if state.exists() and requests.exists():
        sn = count_csv(
            state, ("frame", "timestamp_ms", "hand_detected", "motion_active", "change_ratio")
        )
        if sn != nframes:
            raise RuntimeError(f"v3 상태 CSV가 불완전합니다: {state} ({sn}/{nframes})")
        print("  v3 결과 재사용", flush=True)
    elif state.exists() or requests.exists():
        raise RuntimeError(f"v3 결과 일부만 존재하여 자동으로 덮어쓰지 않습니다: {v3dir}")
    else:
        print("  v3 상태 머신 처리 중", flush=True)
        container.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".v3_", dir=container) as temp:
            run(
                str(root / "scripts/state_machine_change_guard_v3.py"),
                "--video",
                str(video),
                "--hand",
                str(hand),
                "--motion",
                str(motion),
                "--output",
                temp,
                "--roi",
                *map(str, roi),
                "--hold-ms",
                "700",
                "--stable-frames",
                "10",
                "--deferred-quiet-ms",
                "300",
                "--min-change-ratio",
                "0.010",
            )
            v3dir.mkdir(parents=True, exist_ok=True)
            for source in Path(temp).glob("*.csv"):
                os.replace(source, v3dir / source.name)

    if not fast.exists():
        run(
            str(root / "experiments/exp1_judge/exp1_fast_boundary_probe.py"),
            "--state",
            str(state),
            "--output",
            str(fast),
            "--exit-ms",
            "230",
            "--quiet-frames",
            "5",
            "--hand-confirm",
            "3",
            "--min-change",
            "0.010",
            "--min-gap-ms",
            "700",
        )
    else:
        print("  FAST 후보 재사용", flush=True)

    if not fused.exists():
        run(
            str(root / "experiments/exp1_judge/exp1_v4_confirm_candidates.py"),
            "--state",
            str(state),
            "--fast",
            str(fast),
            "--v3",
            str(requests),
            "--output-dir",
            str(v4dir),
            "--confirm-ms",
            "180",
            "--min-change",
            "0.010",
            "--dedup-ms",
            "1000",
        )
    else:
        print("  v4 후보 재사용", flush=True)

    if not guarded.exists():
        frames = read(state)
        final_t = int(frames[-1]["timestamp_ms"]) / 1000
        v4 = read(fused)
        final = []
        withheld = []
        for c in v4:
            row = dict(c)
            row["original_time_s"] = c["time_s"]
            if c["source"] == "V3_ONLY":
                t = float(c["time_s"])
                if final_t < t + 0.35:
                    withheld.append({"time_s": c["time_s"], "reason": "INSUFFICIENT_OBSERVATION"})
                    continue
                window = [r for r in frames if t < int(r["timestamp_ms"]) / 1000 <= t + 0.35]
                if any(int(r["hand_detected"]) or int(r["motion_active"]) for r in window):
                    withheld.append({"time_s": c["time_s"], "reason": "REACTIVATED"})
                    continue
                row["time_s"] = f"{t + 0.35:.3f}"
                row["source"] = "V3_ONLY_GUARDED"
            final.append(row)
        final.sort(key=lambda x: float(x["time_s"]))
        atomic_csv(
            guarded,
            final,
            ["time_s", "source", "fast_time_s", "v3_time_s", "status", "original_time_s"],
        )
        atomic_csv(v41dir / "withheld.csv", withheld, ["time_s", "reason"])
    else:
        print("  v4.1 후보 재사용", flush=True)

    n3 = len(read(requests))
    n4 = len(read(fused))
    n41 = len(read(guarded))
    print(f"  완료 | 프레임 {nframes} | v3 후보 {n3} | v4 후보 {n4} | v4.1 후보 {n41}", flush=True)
    return nframes, n3, n4, n41


def main() -> None:
    parser = argparse.ArgumentParser(description="D2 validation rep03 CSV-only offline pipeline")
    parser.add_argument("--only", choices=SESSIONS, help="시범 실행할 영상 하나")
    parser.add_argument(
        "--video-dir", type=Path, default=Path.home() / "Downloads/AssembleGuide_D2/d2_top"
    )
    args = parser.parse_args()
    root = Path.cwd()
    required = [
        root / "scripts/hand_detection_csv_only.py",
        root / "scripts/state_machine_change_guard_v3.py",
        root / "scripts/batch_exp1_dev_remaining.py",
        root / "experiments/exp1_judge/exp1_fast_boundary_probe.py",
        root / "experiments/exp1_judge/exp1_v4_confirm_candidates.py",
        Path.home() / ".cache/assembleguide/hand_landmarker.task",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("필요한 스크립트/모델 없음:\n" + "\n".join(missing))
    names = (args.only,) if args.only else SESSIONS
    print("[Validation rep03] 파라미터 고정 / CSV-only / Test(rep04) 미사용", flush=True)
    results = []
    for i, session in enumerate(names, 1):
        print(f"\n[{i}/{len(names)}] {session}", flush=True)
        nframes, n3, n4, n41 = process(root, args.video_dir.expanduser(), session)
        results.append(
            dict(session=session, frames=nframes, v3=n3, v4=n4, v4_1=n41, gt_checked="NO")
        )
    summary_name = (
        f"validation_processing_summary_{args.only}.csv"
        if args.only
        else "validation_processing_summary.csv"
    )
    out = root / "results/exp1/validation" / summary_name
    atomic_csv(out, results, ["session", "frames", "v3", "v4", "v4_1", "gt_checked"])
    print("\n완료. 요약:", out, flush=True)
    print("GT 라벨링 전이므로 후보 건수는 성능 지표가 아닙니다.", flush=True)


if __name__ == "__main__":
    main()
