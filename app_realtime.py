"""AssembleGuide one-pass D01 file simulation, with current-frame inference.
Not a live webcam validation. All server verdicts remain pending. The D01
first frame must be visually confirmed empty before use. No saved hand or
verdict CSVs are consumed. Stop approval on first unresolved change.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


class StableWindow:
    """Causal sampling after a judge request; no future frame lookup."""

    def __init__(self, start, index, count=5, spacing=0.06, duration=0.4, gap=0.15):
        self.start = start
        self.last_t = start
        self.last_index = index - 1
        self.count, self.spacing, self.duration, self.gap = count, spacing, duration, gap
        self.samples = []

    def feed(self, pair, safe, new_request=False):
        t, i = pair.time_s, pair.top.index
        if not safe:
            return "hand_or_motion"
        if i != self.last_index + 1 or t - self.last_t > self.gap or (new_request and self.samples):
            return "gap_or_new_request"
        if t - self.start > self.duration + 1e-9:
            return "window_end"
        self.last_index, self.last_t = i, t
        if not self.samples or t - self.samples[-1].time_s >= self.spacing - 1e-9:
            self.samples.append(pair)
        return "sample_limit" if len(self.samples) == self.count else None


def self_test():
    from types import SimpleNamespace as N

    from check_realtime_verify import can_advance

    def pair(i):
        return N(time_s=i / 30, top=N(index=i))

    w = StableWindow(1 / 30, 1)
    ends = [w.feed(pair(i), True) for i in range(1, 10)]
    assert ends[-1] == "sample_limit" and [p.top.index for p in w.samples] == [1, 3, 5, 7, 9]
    w = StableWindow(1 / 30, 1)
    w.feed(pair(1), True)
    assert w.feed(pair(2), False) == "hand_or_motion"
    w = StableWindow(1 / 30, 1)
    w.feed(pair(1), True)
    assert w.feed(pair(3), True) == "gap_or_new_request"
    w = StableWindow(1 / 30, 1)
    w.feed(pair(1), True)
    assert w.feed(pair(2), True, True) == "gap_or_new_request"
    w = StableWindow(1 / 30, 1, duration=0.04)
    w.feed(pair(1), True)
    w.feed(pair(2), True)
    assert w.feed(pair(3), True) == "window_end"
    assert can_advance("CORRECT", 3, 5, 3)
    assert not can_advance("UNKNOWN", 5, 5, 5)
    assert not can_advance("CORRECT", 2, 5, 2)
    assert not can_advance("CORRECT", 3, 5, 2)
    print("SELF TEST OK: 9 checks (causal window and advancement guard)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--top", default=os.getenv("TOP"))
    p.add_argument("--side", default=os.getenv("SIDE"))
    p.add_argument("--side-offset", type=float, default=1.3)
    p.add_argument("--max-skew-ms", type=float, default=40.0)
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    p.add_argument("--calibration", type=Path, default=ROOT / "configs/calibration/d2.yaml")
    p.add_argument("--data-dir", type=Path, default=ROOT.parent / "AssembleGuide/data/d1")
    p.add_argument(
        "--model", type=Path, default=Path.home() / ".cache/assembleguide/hand_landmarker.task"
    )
    p.add_argument("--output", type=Path, default=ROOT / "runs/realtime/one_pass_d01")
    p.add_argument(
        "--confirm-empty-start",
        action="store_true",
        help="Manually verified first paired frame is empty",
    )
    p.add_argument("--preview", action="store_true")
    p.add_argument("--ar-mode", choices=["2d", "3d"], default="3d")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--api", default=os.getenv("ASSEMBLEGUIDE_API", "http://127.0.0.1:8001"))
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.top or not a.side or not a.confirm_empty_start:
        p.error("Both D01 paths and --confirm-empty-start required")
    if not a.model.is_file():
        p.error(f"Model missing: {a.model}")
    import cv2
    import numpy as np
    import yaml

    from assembleguide.board.pose import estimate_pose
    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.common.design import STUD_MM, footprint, load_blocks, load_design, resolve
    from assembleguide.geometry import GeometryObservation, observe_geometry, render_guidance
    from assembleguide.layer.estimate import LayerConfig
    from assembleguide.recog.recognizer import Recognizer
    from assembleguide.verify.core import (
        ExpectedStep,
        Observation,
        Verdict,
        verify_frame,
        verify_majority,
    )
    from check_d2_ar import save_frame
    from check_d2_verify import orientation, snap
    from check_realtime_hand import HandDetector, Motion
    from check_realtime_verify import can_advance
    from check_top_recognition import CLASSES, read_image
    from realtime_hand import HandGate
    from replay_d2_to_server import request
    from video_source import PairedFileSource

    top_path, side_path = Path(a.top).resolve(), Path(a.side).resolve()
    if (top_path.name, side_path.name) != ("D01_P1_01_TOP.mp4", "D01_P1_01_SIDE.mp4"):
        p.error("This provisional configuration is restricted to D01_P1_01")
    out = a.output.resolve()
    data = a.data_dir.resolve()
    calpath = a.calibration.resolve()
    a.model = a.model.resolve()
    if out.exists():
        raise FileExistsError(f"Output exists: {out}; choose --output NEW_PATH")
    os.chdir(ROOT)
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
    default_plan = resolve(design, blocks)
    halted = False
    results = []
    ref = None
    pending = None
    rid = 0
    n = 0
    last = "START"
    stop = "eof"
    source = None
    last_pair = None
    gate = HandGate(0.41, 5, 0.15)
    mt = Motion((324, 216, 726, 1015), tuple(top["resolution_wh"]))
    ms = Motion(roi, tuple(side["resolution_wh"]))
    sid = None
    records = []
    readback = False
    error = None
    start = time.perf_counter()
    base = a.api.rstrip("/")

    def save_receipt():
        (out / "api_receipt.json").write_text(
            json.dumps(
                dict(
                    session_id=sid,
                    records=records,
                    readback_ok=readback,
                    assembly_verdict="pending",
                ),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    def upload(result, details, pairs, support):
        if not a.upload:
            return
        k = support[-1] if result["action"] == "simulated_accept" else len(details) - 1
        d = details[k] if k >= 0 else {}
        # No mm coordinates: the observed x/y are stud indices.
        e = dict(
            session_id=sid,
            method="final",
            step=result["step_before"],
            t=result["decision_video_time_s"],
            state="judge",
            hand_present=False,
            pred_block=d.get("observed_block"),
            pred_score=d.get("similarity_score"),
            pred_x_mm=None,
            pred_y_mm=None,
            pred_rot=d.get("orientation") if d.get("geometry_ok") else None,
            pred_layer=d.get("layer") if d.get("geometry_ok") else None,
            verdict="pending",
            error_type=None,
            latency_s=None,
        )
        response = request(base, f"/sessions/{sid}/steps", e)
        if response["session_id"] != sid:
            raise RuntimeError("API session mismatch")
        records.append(
            dict(
                event_id=response["event_id"],
                event=e,
                diagnostic_verdict=result["verdict"],
                request_id=result["request_id"],
            )
        )
        save_receipt()

    def finish(win, why, decision_pair, fw, vw, ff, vf):
        nonlocal accepted, plan, ref, halted, last
        before = accepted + 1
        ref_before = ref.top.index
        obs = []
        details = []
        pairs = win.samples
        for pair in pairs:
            o, d = observe(ref, pair)
            obs.append(o)
            details.append(d)
        proposal = plan if plan is not None else first_anchor(obs)
        e = expected((proposal or default_plan)[accepted])
        per = [verify_frame(e, o, min_confidence=0.6) for o in obs]
        all_no_change = bool(obs) and all(o.change_detected is False for o in obs)
        v = (
            verify_majority(
                e, obs, min_confidence=0.6, min_agreeing_frames=3, min_agreement_fraction=0.6
            )
            if obs
            else Verdict("UNKNOWN", total_frames=0)
        )
        if not all_no_change and proposal is None:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="No stable first anchor")
        if v.status == "NO_CHANGE" and not all_no_change:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="Mixed change evidence")
        interrupted = why in (
            "hand_or_motion",
            "gap_or_new_request",
            "eof_in_window",
            "user_interrupt",
        )
        if interrupted:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="Interrupted stable window")
        support = [i for i, d in enumerate(per) if d.status == "CORRECT"]
        if (
            proposal is not None
            and not interrupted
            and can_advance(v.status, v.winning_votes, len(obs), len(support))
        ):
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
            request_time_s=win.start,
            decision_video_time_s=decision_pair.time_s,
            samples=len(obs),
            votes=v.winning_votes,
            verdict=v.status,
            errors=";".join(v.errors),
            window_stop=why,
            action=action,
            assembly_verdict="pending",
        )
        vw.writerow(result)
        vf.flush()
        results.append(result)
        last = v.status
        print(
            f"REQ {rid} STEP {before}: {last} | {v.winning_votes}/{len(obs)} | {action} | ref {ref_before}->{ref.top.index}",
            flush=True,
        )
        # An interrupted window is not a confirmed hand-free event; keep local only.
        if not interrupted:
            upload(result, details, pairs, support)

    def render(pair, state, snapshot=False):
        active = plan or default_plan
        target = active[accepted] if accepted < len(active) else None
        pose = estimate_pose(pair.top.image)
        tracked = bool(pose.ok and not pose.stale)
        obs = GeometryObservation(pose=pose, reason="pending")
        image = render_guidance(
            pair.top.image,
            obs,
            target if tracked else None,
            len(active),
            status="pending",
            camera=camera if a.ar_mode == "3d" else None,
            block_height_mm=float(side["block_height_mm"]),
            plate_surface_z_mm=z,
            max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
        )
        banner = np.zeros((130, image.shape[1], 3), np.uint8)
        lines = [
            f"D01 ONE-PASS SIMULATION | accepted {accepted}/{len(active)} | frame {pair.top.index}",
            f'Target: {target.block if target else "NONE"} | {state} | last {last}',
            f'{"HOLD / REVIEW" if halted else "DIAGNOSTIC"} | assembly PENDING | ref {ref.top.index}',
        ]
        for j, line in enumerate(lines):
            cv2.putText(
                banner,
                line,
                (15, 32 + j * 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (80, 215, 255) if halted else (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        display = np.vstack((banner, image))
        if snapshot:
            save_frame(out / f"ar_{pair.top.index:04d}.jpg", display)
        if a.preview:
            cv2.imshow(
                "AssembleGuide D01 one-pass simulation", cv2.resize(display, (0, 0), fx=0.4, fy=0.4)
            )
            return cv2.waitKey(1) & 255 in (ord("q"), 27)
        return False

    try:
        with ExitStack() as stack:
            source = stack.enter_context(
                PairedFileSource(top_path, side_path, a.side_offset, a.max_skew_ms)
            )
            td = HandDetector(stack, a.model)
            sd = HandDetector(stack, a.model)
            ff = stack.enter_context(
                (out / "frame_votes.csv").open("w", encoding="utf-8", newline="")
            )
            fw = csv.DictWriter(ff, fieldnames=frame_fields)
            fw.writeheader()
            vf = stack.enter_context(
                (out / "step_verdicts.csv").open("w", encoding="utf-8", newline="")
            )
            vw = csv.DictWriter(vf, fieldnames=verdict_fields)
            vw.writeheader()
            hf = stack.enter_context(
                (out / "hand_states.csv").open("w", encoding="utf-8", newline="")
            )
            hw = csv.writer(hf)
            hw.writerow(
                [
                    "top_index",
                    "side_index",
                    "time_s",
                    "side_time_s",
                    "skew_ms",
                    "top_hand_count",
                    "side_hand_count",
                    "top_motion_ratio",
                    "side_motion_ratio",
                    "gate_state",
                    "request",
                ]
            )
            if a.upload:
                if request(base, "/health").get("status") != "ok":
                    raise RuntimeError("API health check failed")
                sid = request(
                    base,
                    "/sessions",
                    {"design_id": "D01", "participant": "ONE_PASS_D01_P1_01", "mode": "ar"},
                )["session_id"]
                save_receipt()
            print("HAND DETECTORS READY | one pass, no saved logs", flush=True)
            for pair in source:
                n += 1
                last_pair = pair
                if pair.top.image.shape[1::-1] != tuple(
                    top["resolution_wh"]
                ) or pair.side.image.shape[1::-1] != tuple(side["resolution_wh"]):
                    raise ValueError("Calibration resolution mismatch")
                th, _ = td.detect(pair.top)
                sh, _ = sd.detect(pair.side)
                tm, sm = mt.update(pair.top.image), ms.update(pair.side.image)
                hand = bool(th or sh)
                motion = tm is None or sm is None or max(tm, sm) >= 0.006
                r = gate.update(pair.time_s, hand, motion)
                snapshot = False
                hw.writerow(
                    [
                        pair.top.index,
                        pair.side.index,
                        pair.time_s,
                        pair.side.time_s,
                        pair.skew_ms,
                        th,
                        sh,
                        tm,
                        sm,
                        r.state,
                        int(r.request),
                    ]
                )
                if ref is None:
                    pose = estimate_pose(pair.top.image)
                    if pair.top.index != 0 or hand or not pose.ok or pose.stale:
                        raise RuntimeError("Initial empty reference not usable")
                    ref = pair
                    snapshot = True
                if pending is not None:
                    why = pending.feed(pair, not (hand or motion), r.request)
                    if why is not None:
                        finish(pending, why, pair, fw, vw, ff, vf)
                        pending = None
                        snapshot = True
                if r.request:
                    rid += 1
                    if halted or accepted == len(design["steps"]):
                        result = dict(
                            request_id=rid,
                            step_before=accepted + 1,
                            step_after=(
                                accepted + 1 if accepted < len(design["steps"]) else "complete"
                            ),
                            reference_top_before=ref.top.index,
                            reference_top_after=ref.top.index,
                            request_time_s=pair.time_s,
                            decision_video_time_s=None,
                            samples=0,
                            votes=0,
                            verdict="BLOCKED" if halted else "COMPLETE_REPLAY",
                            errors="",
                            window_stop="",
                            action="not_evaluated",
                            assembly_verdict="pending",
                        )
                        vw.writerow(result)
                        vf.flush()
                        results.append(result)
                        print(f'REQ {rid}: {result["verdict"]}', flush=True)
                    elif pending is None:
                        pending = StableWindow(pair.time_s, pair.top.index)
                        pending.feed(pair, not (hand or motion))
                if n % 100 == 0:
                    print(f"PAIR {n}: {r.state} | simulated accepted {accepted}", flush=True)
                if snapshot or a.preview:
                    if render(pair, r.state, snapshot):
                        stop = "user_interrupt"
                        break
            if pending is not None and last_pair is not None:
                # An incomplete final window cannot advance, even if some votes agree.
                finish(
                    pending,
                    "eof_in_window" if stop == "eof" else "user_interrupt",
                    last_pair,
                    fw,
                    vw,
                    ff,
                    vf,
                )
            if not n:
                raise RuntimeError("No paired frames processed")
            if a.upload:
                saved = request(base, f"/sessions/{sid}/steps")
                readback = len(saved) == len(records) and all(
                    row["event_id"] == rec["event_id"]
                    and all(row.get(k) == v for k, v in rec["event"].items())
                    for row, rec in zip(saved, records)
                )
                save_receipt()
                if not readback:
                    raise RuntimeError("API readback mismatch")
    except KeyboardInterrupt:
        stop = "user_interrupt"
    except Exception as exc:
        stop = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if a.preview:
            cv2.destroyAllWindows()
        elapsed = time.perf_counter() - start
        summary = dict(
            mode="one_pass_file_simulation",
            stop_reason=stop,
            error=error,
            processed_pairs=n,
            requests=rid,
            simulated_accepted_steps=accepted,
            total_steps=len(design["steps"]),
            counts=dict(Counter(r["verdict"] for r in results)),
            held_on_unaccepted_change=halted,
            side_offset_s=a.side_offset,
            plate_surface_z_mm=z,
            calibration_status=cal.get("status"),
            physical_sync_verified=False,
            assembly_verdict="pending",
            elapsed_wall_s=elapsed,
            processed_pairs_per_second=n / elapsed if elapsed else None,
            api_session_id=sid,
            api_events=len(records),
            api_readback_ok=readback,
            pair_stats=asdict(source.stats) if source else None,
            limitations=[
                "D01 only; manually confirmed empty initial board",
                "provisional calibration and offset; similarity proxy; no area filter",
                "one-pass causal frame sampling, not live webcam timing",
                "no approval, no live retry, stop on first unresolved recorded change",
                "API final is a compatibility label; all verdicts pending",
                "synchronous processing may be too slow for live capture",
            ],
        )
        (out / "realtime_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        print("SAVED:", out)


if __name__ == "__main__":
    main()
