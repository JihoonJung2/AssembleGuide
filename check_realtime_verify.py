"""D01 saved-hand-log replay: causal multi-frame Verify and simulated accepted state.
No new hand inference, no training, no real assembly approval or API upload.
Run in the project root with the original D01 videos and full hand log.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe(row, threshold):
    try:
        motion = [float(row[k]) for k in ("top_motion_ratio", "side_motion_ratio")]
        return int(row["top_hand_count"]) == int(row["side_hand_count"]) == 0 and all(
            math.isfinite(x) and 0 <= x < threshold for x in motion
        )
    except (ValueError, TypeError, KeyError):
        return False


def windows(states, requests, threshold, gap, window=0.4, spacing=0.06, count=5):
    indices = [int(r["top_index"]) for r in states]
    times = [float(r["time_s"]) for r in states]
    sides = [int(r["side_index"]) for r in states]
    if (
        not indices
        or indices[0] != 0
        or any(b <= a for a, b in zip(indices, indices[1:]))
        or any(b <= a for a, b in zip(sides, sides[1:]))
        or not all(math.isfinite(t) for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Invalid or incomplete paired frame log")
    positions = {i: p for p, i in enumerate(indices)}
    if [int(r["request_id"]) for r in requests] != list(range(1, len(requests) + 1)):
        raise ValueError("Invalid request IDs")
    if [int(r["top_index"]) for r in states if int(r["request"])] != [
        int(r["top_index"]) for r in requests
    ]:
        raise ValueError("Request list differs from hand-state log")
    result = []
    for req in requests:
        i = int(req["top_index"])
        start = positions[i]
        first = states[start]
        if (
            int(first["side_index"]) != int(req["side_index"])
            or abs(times[start] - float(req["time_s"])) > 1e-6
            or abs(float(first["side_time_s"]) - float(req["side_time_s"])) > 1e-6
        ):
            raise ValueError("Request pair differs from log")
        selected = []
        last = times[start]
        prev_i = i
        stop = "end_of_log"
        for j in range(start, len(states)):
            row = states[j]
            t = times[j]
            if t - times[start] > window + 1e-9:
                stop = "window_end"
                break
            if j > start and (t - last > gap or indices[j] != prev_i + 1 or int(row["request"])):
                stop = "gap_or_new_request"
                break
            if not safe(row, threshold):
                stop = "hand_or_motion"
                break
            last = t
            prev_i = indices[j]
            if not selected or t - float(selected[-1]["time_s"]) >= spacing - 1e-9:
                selected.append(row)
            if len(selected) == count:
                stop = "sample_limit"
                break
        result.append((req, selected, stop))
    return result


def can_advance(status, votes, total, supporting):
    return (
        status == "CORRECT"
        and total >= 3
        and votes >= 3
        and votes / total >= 0.6
        and supporting >= 3
    )


def self_test():
    def row(i, hand=0, motion=0.0):
        return dict(
            top_index=i,
            side_index=i + 39,
            time_s=i / 30,
            side_time_s=(i + 39) / 30,
            request=int(i == 1),
            top_hand_count=hand,
            side_hand_count=0,
            top_motion_ratio=motion,
            side_motion_ratio=0.0,
        )

    r = dict(row(1), request_id=1)
    rows = [row(i) for i in range(20)]
    assert [int(x["top_index"]) for x in windows(rows, [r], 0.006, 0.15)[0][1]] == [1, 3, 5, 7, 9]
    rows[4] = row(4, hand=1)
    assert len(windows(rows, [r], 0.006, 0.15)[0][1]) == 2
    rows[4] = row(4, motion=0.006)
    assert windows(rows, [r], 0.006, 0.15)[0][2] == "hand_or_motion"
    assert can_advance("CORRECT", 3, 5, 3)
    assert not can_advance("UNKNOWN", 5, 5, 5)
    assert not can_advance("CORRECT", 2, 5, 2)
    assert not can_advance("CORRECT", 3, 5, 2)
    assert not can_advance("WRONG_POSITION", 5, 5, 5)
    print("SELF TEST OK: 8 checks (window, safety, advancement guard)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--side", default=os.getenv("SIDE"))
    p.add_argument("--hand-dir", type=Path, default=ROOT / "runs/realtime/hand_check_full")
    p.add_argument("--output", type=Path, default=ROOT / "runs/realtime/verify_check")
    p.add_argument("--side-offset", type=float, default=1.3)
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument("--data-dir", type=Path, default=ROOT.parent / "AssembleGuide/data/d1")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.top or not a.side:
        p.error("Set TOP/SIDE or pass both paths")
    import cv2
    import numpy as np
    import yaml

    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.common.design import STUD_MM, footprint, load_blocks, load_design, resolve
    from assembleguide.geometry import observe_geometry
    from assembleguide.layer.estimate import LayerConfig
    from assembleguide.recog.recognizer import Recognizer
    from assembleguide.verify.core import (
        ExpectedStep,
        Observation,
        Verdict,
        verify_frame,
        verify_majority,
    )
    from check_d2_verify import orientation, snap
    from check_top_recognition import CLASSES, read_image
    from video_source import PairedFileSource

    top_path, side_path = Path(a.top).resolve(), Path(a.side).resolve()
    out = a.output.resolve()
    hand_dir = a.hand_dir.resolve()
    data = a.data_dir.resolve()
    calpath = a.calibration.resolve()
    if out.exists():
        raise FileExistsError(f"Output exists: {out}; choose --output NEW_PATH")
    os.chdir(ROOT)
    hs = json.loads((hand_dir / "hand_summary.json").read_text(encoding="utf-8-sig"))
    if (
        hs["mode"] != "file"
        or hs["stop_reason"] != "eof"
        or abs(float(hs["side_offset_s"]) - a.side_offset) > 1e-9
    ):
        raise ValueError("Use completed file hand log with original offset")
    states = read_rows(hand_dir / "hand_states.csv")
    requests = read_rows(hand_dir / "judge_requests.csv")
    if (
        len(states) != hs["processed_pairs"]
        or len(requests) != hs["judge_requests"]
        or not requests
    ):
        raise ValueError("Hand log count mismatch")
    threshold = float(hs["motion_threshold"])
    gap = float(hs["max_gap_s"])
    if not 0 < threshold <= 1 or not 0 < gap <= 0.2:
        raise ValueError("Invalid hand log parameters")
    groups = windows(states, requests, threshold, gap)
    cal = yaml.safe_load(calpath.read_text(encoding="utf-8-sig"))
    top, side = cal["top"], cal["side"]
    z = a.plate_surface_z_mm if a.plate_surface_z_mm is not None else cal["plate_surface_z_mm"]
    if z is None or not math.isfinite(z):
        p.error("Explicit provisional --plate-surface-z-mm 0 needed")
    camera = CameraIntrinsics(
        matrix=np.asarray(top["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(top["dist_coeffs"], dtype=np.float64),
    )
    layer_cfg = LayerConfig(
        base_y=float(side["base_y"]),
        px_per_mm=float(side["px_per_mm"]),
        block_height_mm=float(side["block_height_mm"]),
        tolerance_mm=float(side["tolerance_mm"]),
    )
    roi = tuple(map(int, side["roi"]))
    wside, hside = side["resolution_wh"]
    if not (0 <= roi[0] < roi[2] <= wside and 0 <= roi[1] < roi[3] <= hside):
        raise ValueError("Invalid side ROI")
    cfgpath = ROOT / "configs/default.yaml"
    cfg = yaml.safe_load(cfgpath.read_text(encoding="utf-8-sig"))
    rcfg = cfg["recog"]
    if rcfg["backbone"] != "dinov2_vits14" or not rcfg["use_head"] or int(rcfg["shots"]) != 5:
        raise ValueError("Expected final DINOv2 5-shot head")
    design = load_design(ROOT / "designs/D01.json")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    w, h = design["plate"]
    model = Recognizer.from_config(str(cfgpath), device="cpu")
    for k in CLASSES:
        imgs = sorted((data / k).glob("*.jpg"))[:5]
        if len(imgs) != 5:
            raise ValueError(f"Missing D1 support: {k}")
        model.register(k, [read_image(x) for x in imgs])
    print("REGISTER OK | diagnostic similarity proxy, no area filter", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    unknown = Observation(None, None, None, None, None, None, None)

    def observe(ref, cur):
        o = observe_geometry(
            ref.top.image,
            cur.top.image,
            ref.side.image,
            cur.side.image,
            layer_cfg=layer_cfg,
            camera=camera,
            side_roi=roi,
            plate_surface_z_mm=z,
            max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
        )
        height = getattr(o.layer_result, "height_mm", None)
        result = dict(
            geometry_reason=o.reason,
            geometry_ok=bool(o.ok),
            height_mm=height,
            observed_block=None,
            similarity_score=None,
            x=None,
            y=None,
            layer=None,
            orientation=None,
        )
        if o.block is None:
            return (
                Observation(False, None, None, None, None, None, None)
                if o.reason == "no_new_block"
                else unknown
            ), result
        if o.block.region.touches_edge:
            result["geometry_reason"] = "edge_touch_review"
            return unknown, result
        pred = model.predict(cv2.cvtColor(o.block.crop, cv2.COLOR_RGB2BGR))
        bid = pred.block_id if pred.block_id in blocks else None
        score = float(pred.score)
        if not math.isfinite(score) or not 0 <= score <= 1 or bid is None:
            score = None
        x = y = rot = layer = None
        if o.ok and o.center_mm is not None and bid is not None:
            layer = o.layer
            rot, fr = orientation(getattr(o, "corrected_angle_deg", None), blocks[bid], 15.0)
            if fr is not None:
                sx, sy = footprint(blocks[bid], fr)
                x, y = snap(*o.center_mm, sx, sy, STUD_MM, 0.45)
                if x is not None and not (0 <= x and 0 <= y and x + sx <= w and y + sy <= h):
                    x = y = None
        result.update(
            observed_block=bid, similarity_score=score, x=x, y=y, layer=layer, orientation=rot
        )
        return Observation(True, x, y, layer, bid, score, rot), result

    def expected(place):
        return ExpectedStep(
            place.step,
            place.block,
            place.x,
            place.y,
            place.layer,
            None if place.sx == place.sy else place.rot % 180,
        )

    def first_anchor(obs):
        s = design["steps"][0]
        square = blocks[s["block"]]["w"] == blocks[s["block"]]["h"]
        votes = Counter(
            (o.stud_x, o.stud_y)
            for o in obs
            if o.change_detected is True
            and o.brick_id == s["block"]
            and o.layer == s.get("layer", 1)
            and o.confidence is not None
            and o.confidence >= 0.6
            and o.stud_x is not None
            and o.stud_y is not None
            and (square or o.orientation == s.get("rot", 0) % 180)
        )
        if not votes:
            return None
        (x, y), n = votes.most_common(1)[0]
        if n < 3 or n / len(obs) < 0.6:
            return None
        plan = resolve(design, blocks, start=(x, y))
        if any(not (0 <= q.x and 0 <= q.y and q.x + q.sx <= w and q.y + q.sy <= h) for q in plan):
            return None
        return plan

    frame_fields = [
        "request_id",
        "step",
        "reference_top_index",
        "top_index",
        "side_index",
        "time_s",
        "geometry_reason",
        "geometry_ok",
        "height_mm",
        "observed_block",
        "similarity_score",
        "x",
        "y",
        "layer",
        "orientation",
        "frame_verdict",
    ]
    verdict_fields = [
        "request_id",
        "step_before",
        "step_after",
        "reference_top_before",
        "reference_top_after",
        "request_time_s",
        "decision_video_time_s",
        "samples",
        "votes",
        "verdict",
        "errors",
        "window_stop",
        "action",
        "assembly_verdict",
    ]
    accepted = 0
    plan = None
    halted = False
    results = []
    with (
        PairedFileSource(top_path, side_path, a.side_offset, 40.0) as source,
        (out / "frame_votes.csv").open("w", encoding="utf-8", newline="") as ff,
        (out / "step_verdicts.csv").open("w", encoding="utf-8", newline="") as vf,
    ):
        fw = csv.DictWriter(ff, fieldnames=frame_fields)
        fw.writeheader()
        vw = csv.DictWriter(vf, fieldnames=verdict_fields)
        vw.writeheader()
        iterator = iter(source)
        current = next(iterator, None)
        if current is None or current.top.index != 0:
            raise RuntimeError("Missing initial pair")

        def validate(pair, row):
            if (
                pair.top.index != int(row["top_index"])
                or pair.side.index != int(row["side_index"])
                or abs(pair.time_s - float(row["time_s"])) > 1e-6
                or abs(pair.side.time_s - float(row["side_time_s"])) > 1e-6
            ):
                raise ValueError("Paired frame differs from saved log")
            if pair.top.image.shape[1::-1] != tuple(top["resolution_wh"]) or pair.side.image.shape[
                1::-1
            ] != tuple(side["resolution_wh"]):
                raise ValueError("Calibration resolution mismatch")

        validate(current, states[0])
        ref = current  # D01 start visually verified empty earlier
        for req, chosen, stop in groups:
            rid = int(req["request_id"])
            before = accepted + 1
            ref_before = ref.top.index
            observed = []
            details = []
            pairs = []
            if halted or accepted == len(design["steps"]):
                v = Verdict("BLOCKED" if halted else "COMPLETE_REPLAY")
                action = "not_evaluated"
            else:
                for row in chosen:
                    target = int(row["top_index"])
                    while current is not None and current.top.index < target:
                        current = next(iterator, None)
                    if current is None:
                        raise RuntimeError("Missing requested frame")
                    validate(current, row)
                    obs, detail = observe(ref, current)
                    observed.append(obs)
                    details.append(detail)
                    pairs.append(current)
                proposal = plan if plan is not None else first_anchor(observed)
                all_no_change = bool(observed) and all(o.change_detected is False for o in observed)
                e = expected((proposal or resolve(design, blocks))[accepted])
                per = [verify_frame(e, o, min_confidence=0.6) for o in observed]
                v = verify_majority(
                    e,
                    observed,
                    min_confidence=0.6,
                    min_agreeing_frames=3,
                    min_agreement_fraction=0.6,
                )
                # Before the first anchor, default position is NOT a basis for accepting or rejecting a placement.
                if not all_no_change and proposal is None:
                    v = Verdict(
                        "UNKNOWN", total_frames=len(observed), details="No stable first anchor"
                    )
                if v.status == "NO_CHANGE" and not all_no_change:
                    v = Verdict(
                        "UNKNOWN", total_frames=len(observed), details="Mixed change evidence"
                    )
                if stop in ("hand_or_motion", "gap_or_new_request"):
                    v = Verdict(
                        "UNKNOWN",
                        total_frames=len(observed),
                        details="Interrupted stable sampling window",
                    )
                support = [i for i, d in enumerate(per) if d.status == "CORRECT"]
                if proposal is not None and can_advance(
                    v.status, v.winning_votes, len(observed), len(support)
                ):
                    # Last actual frame supporting accepted majority; keep original-resolution BGR.
                    ref = pairs[support[-1]]
                    plan = proposal
                    accepted += 1
                    action = "simulated_accept"
                elif v.status == "NO_CHANGE" and all_no_change:
                    action = "keep_reference_no_change"
                else:
                    action = "hold_and_stop_sequence"
                    halted = True
                for pair, d, ver in zip(pairs, details, per):
                    fw.writerow(
                        dict(
                            request_id=rid,
                            step=before,
                            reference_top_index=ref_before,
                            top_index=pair.top.index,
                            side_index=pair.side.index,
                            time_s=pair.time_s,
                            frame_verdict=ver.status,
                            **d,
                        )
                    )
                ff.flush()
            result = dict(
                request_id=rid,
                step_before=before,
                step_after=accepted + 1 if accepted < len(design["steps"]) else "complete",
                reference_top_before=ref_before,
                reference_top_after=ref.top.index,
                request_time_s=req["time_s"],
                decision_video_time_s=pairs[-1].time_s if pairs else None,
                samples=len(observed),
                votes=v.winning_votes,
                verdict=v.status,
                errors=";".join(v.errors),
                window_stop=stop,
                action=action,
                assembly_verdict="pending",
            )
            vw.writerow(result)
            vf.flush()
            results.append(result)
            print(
                f"REQ {rid} STEP {before}: {v.status} | {v.winning_votes}/{len(observed)} | {action} | ref {ref_before}->{ref.top.index}",
                flush=True,
            )
    summary = dict(
        mode="saved_hand_log_multiframe_replay",
        requests=len(requests),
        simulated_accepted_steps=accepted,
        total_steps=len(design["steps"]),
        counts=dict(Counter(r["verdict"] for r in results)),
        stopped_on_unaccepted_change=halted,
        physical_sync_verified=False,
        assembly_verdict="pending",
        limitations=[
            "D01 only; initial board previously visually inspected",
            "provisional calibration and offset; similarity proxy; no area filter",
            "5 samples max, 3 votes min and 60 percent; correlated frames",
            "uses saved hand/motion log, not live timing",
            "simulated reference updates only; no API upload or actual approval",
            "stop on first unresolved change in recorded sequence; live retry not implemented",
        ],
    )
    (out / "verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("SAVED:", out)


if __name__ == "__main__":
    main()
