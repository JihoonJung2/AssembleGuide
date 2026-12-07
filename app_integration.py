"""AssembleGuide integration entry point, phase 1: readiness and offline B v4.1.
Uses the merged A/B/C tree. No baseline comparisons, GT, or model training.
Candidates are not assembly verdicts. No real-time or calibrated A/C judge yet.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HAND_MODEL = Path.home() / ".cache/assembleguide/hand_landmarker.task"


def setup():
    os.chdir(ROOT)
    for path in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/exp1_judge"):
        sys.path.insert(0, str(path))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def guard_v41(states, fused):
    """Reuse the frozen 350ms V3_ONLY guard from batch_exp1_validation.py."""
    if not states:
        raise ValueError("No state frames")
    times = [int(r["timestamp_ms"]) / 1000 for r in states]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("State timestamps must increase")
    final, withheld = [], []
    for c in fused:
        row = dict(c)
        row["original_time_s"] = c["time_s"]
        if c["source"] == "V3_ONLY":
            t = float(c["time_s"])
            if times[-1] < t + 0.35:
                withheld.append({"time_s": c["time_s"], "reason": "INSUFFICIENT_OBSERVATION"})
                continue
            window = [r for tt, r in zip(times, states) if t < tt <= t + 0.35]
            if any(int(r["hand_detected"]) or int(r["motion_active"]) for r in window):
                withheld.append({"time_s": c["time_s"], "reason": "REACTIVATED"})
                continue
            row["time_s"] = f"{t + .35:.3f}"
            row["source"] = "V3_ONLY_GUARDED"
        final.append(row)
    return sorted(final, key=lambda x: float(x["time_s"])), withheld


def candidate_pipeline(states, v3):
    from exp1_fast_boundary_probe import propose_boundaries
    from exp1_v4_confirm_candidates import confirm_fast_candidates, fuse_confirmed

    fast = propose_boundaries(
        states,
        exit_ms=230,
        quiet_frames=5,
        hand_window=8,
        hand_confirm=3,
        min_change=0.010,
        min_gap_ms=700,
    )
    approved, rejected = confirm_fast_candidates(
        states, fast, confirm_ms=180, max_motion_frames=1, quiet_tail_frames=3, min_change=0.010
    )
    fused = fuse_confirmed(approved, v3, dedup_ms=1000)
    final, withheld = guard_v41(states, fused)
    return final, withheld, approved, rejected


def check_guard():
    # Synthetic unit fixture, not measured video results.
    states = [
        dict(
            timestamp_ms=i * 50,
            frame=i,
            hand_detected=0,
            motion_active=0,
            change_ratio=0.02,
            state="READY",
        )
        for i in range(31)
    ]
    v3 = [{"time_s": 0.5}, {"time_s": 1.4}]
    final, held, _, _ = candidate_pipeline(states, v3)
    assert len(final) == 1 and final[0]["source"] == "V3_ONLY_GUARDED"
    assert abs(float(final[0]["time_s"]) - 0.85) < 1e-9
    assert held[0]["reason"] == "INSUFFICIENT_OBSERVATION"
    states[12]["hand_detected"] = 1
    final, held, _, _ = candidate_pipeline(states, v3)
    assert not final and held[0]["reason"] == "REACTIVATED"
    print("V4.1 GUARD CHECK OK (synthetic fixture only)")


def check():
    import mediapipe as mp
    import yaml

    from assembleguide.common.design import check_design, load_blocks, load_design
    from assembleguide.geometry import observe_geometry, render_guidance
    from assembleguide.recog.recognizer import Recognizer
    from assembleguide.verify.core import verify_majority

    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8-sig"))
    assert cfg["change"]["color"]["shadow_hue_tol"] == 5
    assert cfg["change"]["color"]["shadow_sat_tol"] == 25
    recog = cfg["recog"]
    assert recog["backbone"] == "dinov2_vits14" and recog["use_head"]
    assert all(callable(f) for f in (observe_geometry, render_guidance, verify_majority))
    print("A/B/C IMPORT AND CONFIG OK")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    for p in sorted((ROOT / "designs").glob("D*.json")):
        design = load_design(p)
        errors = check_design(design, blocks, tuple(design["plate"]))
        if errors:
            raise ValueError(f"{p.name}: {errors}")
    print("DESIGN CHECK OK")
    if not HAND_MODEL.is_file():
        raise FileNotFoundError(HAND_MODEL)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(options):
        print("HAND MODEL LOAD OK")
    model = Recognizer.from_config(str(ROOT / "configs/default.yaml"), device="cpu")
    if model.head is None:
        raise RuntimeError("Recognition head not loaded")
    print("FEWSHOT MODEL LOAD OK")
    check_guard()
    print("INTEGRATION READINESS CHECK PASSED")
    print("No actual assembly verdict or live video was tested.")


def run_script(relative, *args):
    subprocess.run(
        [sys.executable, "-u", str(ROOT / relative), *map(str, args)], cwd=ROOT, check=True
    )


def video_candidates(top, design, output, roi=None):
    """Run one TOP recording through B's existing feature/candidate code only."""
    from batch_exp1_dev_remaining import ROIS, motion_csv

    if not top.is_file():
        raise FileNotFoundError(top)
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    roi = tuple(roi) if roi is not None else ROIS[design]
    output.mkdir(parents=True)
    prep = output / "preprocess"
    prep.mkdir()
    hand = prep / f"{top.stem}_hand_v2.csv"
    motion = prep / f"{top.stem}_motion.csv"
    preview = prep / f"{top.stem}_roi_preview.jpg"
    run_script("scripts/hand_detection_csv_only.py", top, "--output-dir", prep)
    n = motion_csv(top, roi, motion, preview)
    if len(read_csv(hand)) != n or len(read_csv(motion)) != n:
        raise RuntimeError("Hand and motion frame counts differ")
    v3dir = output / "v3"
    run_script(
        "scripts/state_machine_change_guard_v3.py",
        "--video",
        top,
        "--hand",
        hand,
        "--motion",
        motion,
        "--output",
        v3dir,
        "--roi",
        *roi,
        "--hold-ms",
        "700",
        "--stable-frames",
        "10",
        "--deferred-quiet-ms",
        "300",
        "--min-change-ratio",
        "0.010",
    )
    states = read_csv(v3dir / "state_machine_frames.csv")
    if len(states) != n:
        raise RuntimeError("State and video frame counts differ")
    final, withheld, approved, rejected = candidate_pipeline(
        states, read_csv(v3dir / "verify_requests.csv")
    )
    write_csv(
        output / "candidates.csv",
        final,
        ["time_s", "source", "fast_time_s", "v3_time_s", "status", "original_time_s"],
    )
    write_csv(output / "withheld.csv", withheld, ["time_s", "reason"])
    fields = [
        "fast_time_s",
        "confirm_time_s",
        "status",
        "reason",
        "motion_frames",
        "change_ratio_at_confirmation",
    ]
    write_csv(output / "confirmed_fast.csv", approved, fields)
    write_csv(output / "rejected_fast.csv", rejected, fields)
    print(f"V4.1 OFFLINE CANDIDATES: {len(final)} (not assembly verdicts)")
    print(f'Output: {output / "candidates.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Check merged imports, config, model loading and candidate guard")
    v = sub.add_parser("candidates", help="One D2 TOP video, offline B v4.1 candidate generation")
    v.add_argument("--top", type=Path, required=True)
    v.add_argument("--design", choices=["D01", "D02"], required=True)
    v.add_argument(
        "--output", type=Path, required=True, help="New folder, never overwrite existing results"
    )
    v.add_argument(
        "--roi", nargs=4, type=int, help="Optional ROI in B original 1080x1920 coordinate system"
    )
    args = p.parse_args()
    if args.command == "candidates":
        args.top, args.output = args.top.expanduser().resolve(), args.output.expanduser().resolve()
    setup()
    if args.command == "check":
        check()
    else:
        video_candidates(args.top, args.design, args.output, args.roi)


if __name__ == "__main__":
    main()
