"""D01 recorded-state AR replay. No live inference or real assembly approval.
Use saved step_verdicts/frame_votes; apply decisions only at their sample frame.
Member A renderer is reused; UNKNOWN is displayed by the integration banner.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def events(verdicts, votes):
    """Check saved transitions; derive the first accepted anchor from votes."""
    groups = {}
    for v in votes:
        groups.setdefault(int(v["request_id"]), []).append(v)
    result = []
    step, ref, halted, last, anchor = 1, 0, False, -1, None
    for i, r in enumerate(verdicts, 1):
        rid = int(r["request_id"])
        if rid != i or r["assembly_verdict"] != "pending":
            raise ValueError("Invalid request or non-diagnostic approval")
        if (int(r["step_before"]), int(r["reference_top_before"])) != (step, ref):
            raise ValueError("Discontinuous step or reference")
        status = r["verdict"]
        group = groups.get(rid, [])
        if status == "BLOCKED":
            if (
                not halted
                or group
                or int(r["samples"])
                or (int(r["step_after"]), int(r["reference_top_after"])) != (step, ref)
            ):
                raise ValueError("Invalid blocked request")
            continue
        if halted or not group or len(group) != int(r["samples"]):
            raise ValueError("Invalid evaluated request")
        if any(int(v["step"]) != step or int(v["reference_top_index"]) != ref for v in group):
            raise ValueError("Vote step/reference mismatch")
        inds = [int(v["top_index"]) for v in group]
        if inds != sorted(set(inds)) or inds[0] <= last:
            raise ValueError("Nonmonotonic sample frames")
        frame = inds[-1]
        last = frame
        if abs(float(group[-1]["time_s"]) - float(r["decision_video_time_s"])) > 1e-6:
            raise ValueError("Decision time mismatch")
        if status == "CORRECT":
            n = sum(v["frame_verdict"] == "CORRECT" for v in group)
            if n < 3 or n / len(group) < 0.6 or int(r["votes"]) < 3:
                raise ValueError("Insufficient correct votes")
            if step == 1:
                coords = Counter(
                    (int(v["x"]), int(v["y"])) for v in group if v["frame_verdict"] == "CORRECT"
                )
                anchor, count = coords.most_common(1)[0]
                if count < 3 or count / len(group) < 0.6:
                    raise ValueError("First anchor lacks majority")
            step += 1
            ref = int(r["reference_top_after"])
            if ref not in [int(v["top_index"]) for v in group if v["frame_verdict"] == "CORRECT"]:
                raise ValueError("Accepted reference is not a correct sample")
        elif status == "NO_CHANGE":
            pass
        else:
            halted = True
        if (int(r["step_after"]), int(r["reference_top_after"])) != (step, ref):
            raise ValueError("Unexpected step/reference transition")
        result.append(
            dict(
                request_id=rid,
                frame=frame,
                step=step,
                ref=ref,
                verdict=status,
                anchor=anchor,
                halted=halted,
            )
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--verify-dir", type=Path, default=ROOT / "runs/realtime/verify_check")
    p.add_argument("--output", type=Path, default=ROOT / "runs/realtime/ar_check")
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument("--mode", choices=["2d", "3d"], default="2d")
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    p.add_argument(
        "--preview", action="store_true", help="Show saved-state guide on sequential video frames"
    )
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    es = events(rows(a.verify_dir / "step_verdicts.csv"), rows(a.verify_dir / "frame_votes.csv"))
    if not es:
        raise ValueError("No evaluated decisions")
    print("TRANSITIONS:", [(e["frame"], e["step"], e["verdict"]) for e in es])
    if a.self_test:
        print("SAVED STATE VALIDATION OK")
        return
    if not a.top:
        p.error("Set TOP or pass --top")
    import cv2
    import numpy as np
    import yaml

    from assembleguide.board.pose import estimate_pose
    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.common.design import load_blocks, load_design, resolve
    from assembleguide.common.imageio import save_frame
    from assembleguide.geometry import GeometryObservation, render_guidance

    cal = yaml.safe_load(a.calibration.read_text(encoding="utf-8-sig"))
    z = a.plate_surface_z_mm if a.plate_surface_z_mm is not None else cal.get("plate_surface_z_mm")
    if a.mode == "3d" and (z is None or not np.isfinite(z)):
        p.error("3D needs --plate-surface-z-mm")
    camera = (
        None
        if a.mode == "2d"
        else CameraIntrinsics(
            matrix=np.asarray(cal["top"]["camera_matrix"], dtype=float),
            dist_coeffs=np.asarray(cal["top"]["dist_coeffs"], dtype=float),
        )
    )
    design = load_design(ROOT / "designs/D01.json")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    plan = resolve(design, blocks)
    n = len(plan)
    w, h = design["plate"]
    cap = cv2.VideoCapture(str(Path(a.top).resolve()))
    if not cap.isOpened():
        raise RuntimeError("Cannot open TOP video")
    out = a.output / a.mode
    if out.exists():
        cap.release()
        raise FileExistsError(f"{out} exists; select --output NEW_PATH")
    out.mkdir(parents=True)
    state = dict(step=1, ref=0, verdict="START", anchor=None, halted=False, request_id=0)
    at = {e["frame"]: e for e in es}
    saved = []
    idx = 0
    stopped = "eof"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if tuple(frame.shape[1::-1]) != tuple(cal["top"]["resolution_wh"]):
                raise ValueError("TOP resolution mismatch")
            if idx in at:
                state = at[idx]
                if state["anchor"] is not None:
                    plan = resolve(design, blocks, start=state["anchor"])
                    if any(
                        not (0 <= q.x and 0 <= q.y and q.x + q.sx <= w and q.y + q.sy <= h)
                        for q in plan
                    ):
                        raise ValueError("Plan outside board")
            snapshot = idx == 0 or idx in at
            if snapshot or a.preview:
                step = state["step"]
                target = plan[step - 1] if step <= n else None
                pose = estimate_pose(frame)
                tracked = bool(pose.ok and not pose.stale)
                obs = GeometryObservation(pose=pose, reason="pending")
                rendered = render_guidance(
                    frame,
                    obs,
                    target if tracked else None,
                    n,
                    status="pending",
                    camera=camera,
                    block_height_mm=float(cal["side"]["block_height_mm"]),
                    plate_surface_z_mm=float(z or 0),
                    max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
                )
                banner = np.zeros((130, rendered.shape[1], 3), dtype=np.uint8)
                lines = [
                    f"D01 STATE REPLAY | accepted {step-1}/{n} | frame {idx}",
                    f'Current step {step} | target {target.block if target else "NONE"} | ref {state["ref"]}',
                    f'Last: {state["verdict"]} | {"HOLD / REVIEW" if state["halted"] else "SIMULATION"} | assembly PENDING',
                ]
                for j, line in enumerate(lines):
                    cv2.putText(
                        banner,
                        line,
                        (18, 32 + j * 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.73,
                        (100, 220, 255) if state["halted"] and j == 2 else (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                display = np.vstack((banner, rendered))
                if snapshot:
                    name = f'{state["request_id"]:02d}_frame_{idx:04d}.jpg'
                    save_frame(out / name, display)
                    saved.append(
                        dict(
                            frame=idx,
                            request_id=state["request_id"],
                            step=step,
                            reference_top_index=state["ref"],
                            last_verdict=state["verdict"],
                            target=target.block if target else None,
                            board_tracked=tracked,
                            assembly_verdict="pending",
                            image=name,
                        )
                    )
                    print(
                        f'FRAME {idx}: step={step} target={target.block if target else None} | {state["verdict"]} | ref={state["ref"]}',
                        flush=True,
                    )
                if a.preview:
                    cv2.imshow(
                        "D01 state replay (not live)", cv2.resize(display, (0, 0), fx=0.4, fy=0.4)
                    )
                    if cv2.waitKey(1) & 255 in (ord("q"), 27):
                        stopped = "user_interrupt"
                        break
            idx += 1
    finally:
        cap.release()
        if a.preview:
            cv2.destroyAllWindows()
    if stopped == "eof" and len(saved) != len(es) + 1:
        raise ValueError("Video ended before all decisions")
    summary = dict(
        mode="saved_decision_ar_replay",
        stop_reason=stopped,
        render_requested=a.mode,
        frames_read=idx + (stopped == "user_interrupt"),
        snapshots=saved,
        assembly_verdict="pending",
        limitations=[
            "saved verdicts, not live inference",
            "provisional calibration; no measured AR accuracy",
            "halted recorded sequence; live retry not implemented",
        ],
    )
    (out / "ar_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SAVED:", out)


if __name__ == "__main__":
    main()
