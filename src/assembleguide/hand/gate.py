"""Causal hand/motion gate for integration, NOT the offline v4.1 algorithm.
A request is an invitation to inspect a placement, never an assembly verdict.

실시간 앱용 손 판정 부품: HandGate(손 빠진 뒤 조용하면 판정 요청), HandDetector(MediaPipe),
Motion(ROI 프레임 차분). 값은 configs/default.yaml 의 realtime 섹션에서 넘긴다.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GateResult:
    state: str
    request: bool = False
    quiet_s: float = 0.0
    reason: str = ""


class HandGate:
    def __init__(self, quiet_s=0.41, quiet_frames=5, max_gap_s=0.15, motion_arm_frames=0):
        """motion_arm_frames>0 이면 손이 안 잡혀도 움직임이 연속 N프레임이면 무장(상단만 트랙 2용)."""
        if not (
            math.isfinite(quiet_s)
            and math.isfinite(max_gap_s)
            and quiet_s > 0
            and quiet_frames >= 2
            and max_gap_s > 0
            and motion_arm_frames >= 0
        ):
            raise ValueError("Invalid gate settings")
        self.quiet_s, self.quiet_frames, self.max_gap_s = quiet_s, quiet_frames, max_gap_s
        self.last_t = None
        self.armed = False
        self.quiet_start = None
        self.n_quiet = 0
        self.motion_arm_frames = int(motion_arm_frames)
        self.n_motion = 0

    def reset_quiet(self):
        self.quiet_start = None
        self.n_quiet = 0

    def update(self, t, hand, motion):
        if not math.isfinite(t) or (self.last_t is not None and t <= self.last_t):
            raise ValueError("Timestamps must be finite and strictly increasing")
        gap = self.last_t is not None and t - self.last_t > self.max_gap_s
        self.last_t = t
        if gap:
            self.reset_quiet()
            self.armed = False
            self.n_motion = 0
        self.n_motion = self.n_motion + 1 if motion and not hand else 0
        if hand:
            self.armed = True
            self.reset_quiet()
            return GateResult("HAND_IN", reason="hand_detected")
        if gap:
            return GateResult("IDLE", reason="frame_gap_reset")
        if not self.armed and self.motion_arm_frames and self.n_motion >= self.motion_arm_frames:
            self.armed = True
            self.reset_quiet()
            return GateResult("HAND_IN", reason="motion_armed")
        if not self.armed:
            return GateResult("IDLE", reason="await_hand")
        if motion:
            self.reset_quiet()
            return GateResult("SETTLING", reason="motion")
        if self.quiet_start is None:
            self.quiet_start = t
        self.n_quiet += 1
        elapsed = t - self.quiet_start
        if elapsed + 1e-9 >= self.quiet_s and self.n_quiet >= self.quiet_frames:
            self.armed = False
            self.reset_quiet()
            return GateResult("JUDGE_REQUEST", True, elapsed, "quiet_after_hand")
        return GateResult("SETTLING", quiet_s=elapsed, reason="quiet_wait")


class HandDetector:
    """MediaPipe 손 검출 (영상 모드). 정방향에서 못 찾으면 90도 돌려 한 번 더 본다."""

    def __init__(self, stack, model, min_confidence: float = 0.35, num_hands: int = 2):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self.normal = stack.enter_context(
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )
        self.rotated = stack.enter_context(
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )
        self.last_ms = -1

    def detect(self, frame):
        """프레임(.image, .time_s) → (손 개수, 돌린 화면에서 찾았는지)."""
        # Separate trackers for each view and orientation. Preserve native frame.
        ms = max(int(frame.time_s * 1000), self.last_ms + 1)
        self.last_ms = ms

        def run(detector, bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return detector.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms
            ).hand_landmarks

        normal = run(self.normal, frame.image)
        if normal:
            return len(normal), False
        rotated = run(self.rotated, cv2.rotate(frame.image, cv2.ROTATE_90_CLOCKWISE))
        return len(rotated), bool(rotated)


class Motion:
    """ROI 안 연속 프레임 차분 → 바뀐 픽셀 비율 (첫 프레임은 None)."""

    def __init__(self, roi, native_wh, diff_thresh: int = 25):
        self.roi, self.native_wh, self.diff_thresh = roi, native_wh, diff_thresh
        self.previous = None

    def update(self, image) -> float | None:
        """새 프레임 → 직전 프레임 대비 바뀐 픽셀 비율."""
        h, w = image.shape[:2]
        nw, nh = self.native_wh
        x1, y1, x2, y2 = self.roi
        x1, x2 = round(x1 * w / nw), round(x2 * w / nw)
        y1, y2 = round(y1 * h / nh), round(y2 * h / nh)
        crop = image[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if not crop.size:
            raise ValueError("Empty motion ROI")
        gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        last, self.previous = self.previous, gray
        if last is None or last.shape != gray.shape:
            return None
        diff = cv2.absdiff(last, gray)
        mask = cv2.threshold(diff, self.diff_thresh, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return float(cv2.countNonZero(mask) / mask.size)
