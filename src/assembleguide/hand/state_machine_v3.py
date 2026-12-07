"""AssembleGuide B — 상태 머신 v3 (개발용 검증 후보).

D2 세션별 MediaPipe 검출 CSV + OpenCV 움직임 CSV + 원본 TOP 영상 입력.
실행 예시:
  python scripts/state_machine_change_guard_v3.py \
    --video "$HOME/Downloads/AssembleGuide_D2/d2_top/D02_P1_01_TOP.mp4" \
    --hand results/hand_demo/D02_P1_01_TOP_hand_v2.csv \
    --motion results/hand_demo/D02_P1_01_TOP_motion.csv \
    --output results/exp1/state_machine_v3/D02_P1_01_TOP \
    --roi 347 206 746 1009

실험에서 변경한 값: deferred-quiet-ms=300, min-change-ratio=0.010.
이 값은 개발용 3개 영상에서 테스트한 임시 설정이며 최적값/최종 성능이 아님.

원형 스크립트: state_machine_cooldown_candidate.py.

This is not final assembly correctness validation. It consumes the existing hand
and motion CSVs plus an original video, writes detailed event logs, and adds a
*conservative candidate* to re-check work that begins during COOLDOWN.

Known limitations:
- Temporary HSV red/blue/yellow mask is NOT A's ArUco-aligned change model.
- Motion-only activity can be lighting/noise, not a confirmed hand/placement.
- End-of-video pending work is NOT counted as a verified step.
- Do NOT tune against evaluation/hold-out sessions or assume 1.5% is optimal.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

BASE_W, BASE_H = 1080, 1920
BASE_ROI = (324, 216, 726, 1015)


def read_csv(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def color_mask(frame, roi):
    x1, y1, x2, y2 = roi
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = ((h < 14) | (h > 169)) & (s > 65) & (v > 55)
    blue = (h > 92) & (h < 136) & (s > 65) & (v > 45)
    yellow = (h > 14) & (h < 42) & (s > 60) & (v > 70)
    return cv2.morphologyEx(
        (red | blue | yellow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )


def main():
    ap = argparse.ArgumentParser(description="B파트 COOLDOWN 보류 후보 v3 (실험용, 기존 코드 보존)")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--hand", type=Path, required=True)
    ap.add_argument("--motion", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--roi", type=int, nargs=4, default=BASE_ROI)
    ap.add_argument("--hold-ms", type=int, default=700)
    ap.add_argument("--stable-frames", type=int, default=10)
    ap.add_argument("--motion-confirm-frames", type=int, default=3)
    ap.add_argument("--cooldown-frames", type=int, default=5)
    ap.add_argument(
        "--deferred-quiet-ms",
        type=int,
        default=300,
        help="COOLDOWN 중 새 작업 후보를 마지막 활동 이후 대기시키는 시간(실험값)",
    )
    ap.add_argument(
        "--min-change-ratio",
        type=float,
        default=0.010,
        help="임시 HSV 변화 게이트: 최종 판정/정오 결과 아님",
    )
    a = ap.parse_args()
    if (
        min(a.stable_frames, a.motion_confirm_frames, a.cooldown_frames) < 1
        or min(a.hold_ms, a.deferred_quiet_ms) < 0
    ):
        ap.error("시간/프레임 파라미터를 확인하세요")
    if not 0 < a.min_change_ratio < 1:
        ap.error("min-change-ratio must be in (0,1)")

    hand_rows, motion_rows = read_csv(a.hand), read_csv(a.motion)
    if not hand_rows or len(hand_rows) != len(motion_rows):
        raise ValueError("hand/motion CSV 프레임 수가 다릅니다")

    cap = cv2.VideoCapture(str(a.video.expanduser()))
    if not cap.isOpened():
        raise FileNotFoundError(a.video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = tuple(round(c * (w / BASE_W if i % 2 == 0 else h / BASE_H)) for i, c in enumerate(a.roi))
    x1, y1, x2, y2 = roi
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x1 >= x2 or y1 >= y2:
        cap.release()
        raise ValueError(f"ROI {roi} is outside {w}x{h}")

    state = "READY"
    baseline = None
    last_hand = None
    last_active = None
    stable_n = 0
    cooldown_still = 0
    motion_streak = 0
    origin = ""
    frame_rows = []
    requests = []
    skipped = []
    deferred = []
    prev_t = -1

    try:
        for hr, mr in zip(hand_rows, motion_rows):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"영상 프레임 읽기 실패 at frame {hr['frame']}")
            idx = int(hr["frame"])
            t = int(hr["timestamp_ms"])
            if idx != int(mr["frame"]) or t <= prev_t or abs(t - int(mr["timestamp_ms"])) > 40:
                raise ValueError(f"검출 CSV 불일치: frame {idx}")
            prev_t = t
            mask = color_mask(frame, roi)
            if baseline is None:
                baseline = mask.copy()
            change = float(np.mean(mask != baseline))
            raw_hand = bool(int(hr["hand_detected"]))
            moving = bool(int(mr["motion_active"]))
            if raw_hand:
                last_hand = t
            held = last_hand is not None and t - last_hand <= a.hold_ms
            active = moving or held
            motion_streak = motion_streak + 1 if moving else 0
            event = ""

            if state == "READY":
                if held or motion_streak >= a.motion_confirm_frames:
                    state = "WORK_ACTIVE"
                    origin = "hand" if held else "motion_only"
                    event = "WORK_START"
                    stable_n = 0
            elif state == "WORK_ACTIVE":
                if not active:
                    state = "STABILIZING"
                    stable_n = 1
            elif state == "STABILIZING":
                if active:
                    state = "WORK_ACTIVE"
                    stable_n = 0
                else:
                    stable_n += 1
                    if stable_n >= a.stable_frames:
                        row = {
                            "frame": idx,
                            "time_s": round(t / 1000, 3),
                            "origin": origin,
                            "change_ratio": round(change, 6),
                            "from_cooldown": 0,
                        }
                        if change >= a.min_change_ratio:
                            event = "VERIFY_REQUEST"
                            requests.append(row)
                            baseline = mask.copy()
                        else:
                            event = "SKIP_NO_CHANGE"
                            skipped.append(row)
                        state = "COOLDOWN"
                        cooldown_still = 0
                        stable_n = 0
                        origin = ""
            elif state == "COOLDOWN":
                # Old code discarded all activity here. Keep a candidate only after
                # motion confirmation; never issue an immediate verification.
                if held or motion_streak >= a.motion_confirm_frames:
                    state = "DEFERRED_WORK"
                    origin = "cooldown_hand" if held else "cooldown_motion"
                    last_active = t
                    stable_n = 0
                    event = "DEFERRED_START"
                    deferred.append(
                        {
                            "frame": idx,
                            "time_s": round(t / 1000, 3),
                            "event": event,
                            "reason": origin,
                            "change_ratio": round(change, 6),
                        }
                    )
                else:
                    cooldown_still = cooldown_still + 1 if not active else 0
                    if cooldown_still >= a.cooldown_frames:
                        state = "READY"
                        motion_streak = 0
            elif state == "DEFERRED_WORK":
                # Debounce even motion-only start: a quiet period + consecutive stable
                # frames is required before any *candidate* VERIFY event.
                if active:
                    last_active = t
                    stable_n = 0
                elif last_active is not None and t - last_active >= a.deferred_quiet_ms:
                    stable_n += 1
                    if stable_n >= a.stable_frames:
                        row = {
                            "frame": idx,
                            "time_s": round(t / 1000, 3),
                            "origin": origin,
                            "change_ratio": round(change, 6),
                            "from_cooldown": 1,
                        }
                        if change >= a.min_change_ratio:
                            event = "VERIFY_REQUEST"
                            requests.append(row)
                            baseline = mask.copy()
                        else:
                            event = "SKIP_NO_CHANGE"
                            skipped.append(row)
                        deferred.append(
                            {
                                "frame": idx,
                                "time_s": round(t / 1000, 3),
                                "event": event,
                                "reason": "post_cooldown_stable",
                                "change_ratio": round(change, 6),
                            }
                        )
                        state = "COOLDOWN"
                        cooldown_still = 0
                        stable_n = 0
                        origin = ""
            else:
                raise RuntimeError(f"Unexpected state: {state}")

            frame_rows.append(
                {
                    "frame": idx,
                    "timestamp_ms": t,
                    "hand_detected": int(raw_hand),
                    "hand_held": int(held),
                    "motion_active": int(moving),
                    "motion_ratio": mr["motion_ratio"],
                    "change_ratio": round(change, 6),
                    "state": state,
                    "event": event,
                    "stable_count": stable_n,
                }
            )
        if cap.read()[0]:
            raise ValueError("Video has extra frames beyond detection CSV")
    finally:
        cap.release()

    pending = []
    if state in ("WORK_ACTIVE", "STABILIZING", "DEFERRED_WORK"):
        pending.append(
            {
                "frame": frame_rows[-1]["frame"],
                "time_s": round(frame_rows[-1]["timestamp_ms"] / 1000, 3),
                "state": state,
                "change_ratio": frame_rows[-1]["change_ratio"],
            }
        )
    a.output.mkdir(parents=True, exist_ok=True)
    fields = ["frame", "time_s", "origin", "change_ratio", "from_cooldown"]
    write_csv(a.output / "state_machine_frames.csv", frame_rows, list(frame_rows[0]))
    write_csv(a.output / "verify_requests.csv", requests, fields)
    write_csv(a.output / "skipped_requests.csv", skipped, fields)
    write_csv(
        a.output / "deferred_activity.csv",
        deferred,
        ["frame", "time_s", "event", "reason", "change_ratio"],
    )
    write_csv(
        a.output / "pending_at_end.csv", pending, ["frame", "time_s", "state", "change_ratio"]
    )

    print(f"전체 프레임: {len(frame_rows)} / ROI: {roi}")
    print(
        f"설정: hold={a.hold_ms}ms / stable={a.stable_frames}fr / deferred_quiet={a.deferred_quiet_ms}ms / min_change={a.min_change_ratio:.3f}"
    )
    print(f"VERIFY_REQUEST 후보: {len(requests)}건")
    for x in requests:
        print(
            f"  {x['time_s']:.3f}s, change={x['change_ratio']:.3%}, from_cooldown={x['from_cooldown']}"
        )
    print(
        f"보류: {len(skipped)}건 / COOLDOWN에서 추적한 작업 후보: "
        f"{sum(x['event']=='DEFERRED_START' for x in deferred)}건"
    )
    print(f"종료 시 미완료 후보: {len(pending)}건")
    print(f"결과 폴더: {a.output}")
    print("주의: 후보 요청만 기록. A·C 연동 및 GT 검증 전이므로 정식 조립 판정이 아님.")


if __name__ == "__main__":
    main()
