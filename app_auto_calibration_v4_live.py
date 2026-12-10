"""AssembleGuide live webcam diagnostic, based on app_auto_calibration_v4.py.

Run: python app_auto_calibration_v4_live.py
Requires the existing fix/realtime-integration checkout, D1 images/meta.csv and model weights.
Two distinct webcams. Measured live.yaml required for judging; preview works without it.
A's SIDE auto-calibration is always on for SIDE/BOTH. B's causal v4 is retained.
For live cameras, use a measured SIDE reference instead of D2's fixed pixel geometry.
Host read timestamps are not hardware sync. Diagnostic approvals are not final-board proof.
No existing source or YAML files are modified. Outputs: runs/live_auto_cal_v4/.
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
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

def find_project_root():
    here = Path(__file__).resolve().parent
    for candidate in (here, here / "branches/origin/fix/realtime-integration"):
        if (candidate / "src/assembleguide/app.py").is_file() and (candidate / "configs/default.yaml").is_file():
            return candidate
    raise SystemExit("Place this file in fix/realtime-integration or AssembleGuide-integration-test (with branches/origin/fix/realtime-integration).")


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "src"))
def find_live_calibration():
    here = Path(__file__).resolve().parent
    override = os.getenv("ASSEMBLEGUIDE_LIVE_CALIBRATION")
    if override:
        return Path(override).expanduser().resolve()
    for base in (here, ROOT, here / "AssembleGuide", here.parent / "AssembleGuide", here / "branches/origin/feat/live-camera", ROOT.parent.parent / "feat/live-camera"):
        candidate = base / "configs/calibration/live.yaml"
        if candidate.is_file():
            return candidate.resolve()
    return ROOT / "configs/calibration/live.yaml"

DEFAULT_CALIBRATION = find_live_calibration()


def d1_candidates(here: Path, root: Path, override: str | None = None):
    """Portable, bounded search: project, sibling checkout and nearby parents."""
    paths = []
    if override:
        paths.append(Path(override).expanduser())
    for base in (here, root, *here.parents[:4], *root.parents[:4]):
        paths.extend((base / "data/d1", base / "AssembleGuide/data/d1"))
    seen = set()
    for path in paths:
        path = path.resolve()
        if path not in seen:
            seen.add(path)
            yield path


def find_d1_dir():
    """Find metadata in an existing checkout, never hard-code a user's home."""
    here = Path(__file__).resolve().parent
    override = os.getenv("ASSEMBLEGUIDE_D1")
    for candidate in d1_candidates(here, ROOT, override):
        if (candidate / "meta.csv").is_file():
            return candidate
    return Path(override).expanduser().resolve() if override else here / "data/d1"


def read_d1_meta(d1_dir: Path):
    with (Path(d1_dir) / "meta.csv").open(encoding="utf-8-sig", newline="") as f:
        meta = list(csv.DictReader(f))
    required = {"path", "block_id", "area_mm2"}
    if not meta or not required.issubset(meta[0]):
        raise ValueError("D1 meta.csv requires path, block_id, area_mm2")
    return meta


def resolve_d1_image(d1_dir: Path, raw_path: str):
    # Metadata may contain d1/... or paths relative to the selected D1 directory.
    # Do not depend on the process working directory or another user's home.
    rel = Path(raw_path.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or (rel.parts and ":" in rel.parts[0]):
        raise ValueError(f"D1 metadata path must be relative: {raw_path}")
    candidates = [d1_dir / rel, d1_dir.parent / rel]
    if rel.parts and rel.parts[0].lower() == "d1":
        candidates.insert(0, d1_dir.joinpath(*rel.parts[1:]))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"D1 image missing: {raw_path} (folder: {d1_dir})")


def any_d1_image_exists(d1_dir, meta):
    for row in meta:
        try:
            resolve_d1_image(d1_dir, row["path"])
            return True
        except (ValueError, FileNotFoundError):
            continue
    return False


# --- Embedded layer estimation (A + TOP/BOTH integration) ---


from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LayerConfig:
    base_y: float
    px_per_mm: float
    block_height_mm: float = 19.2
    tolerance_mm: float = 6.0
    diff_thresh: int = 25
    min_area_px: int = 100
    kernel_px: int = 3
    # 윗변이 이 높이(mm) 미만인 덩어리는 버림 (그림자·노출 변화). None = 가장 큰 덩어리 그대로
    min_height_mm: float | None = None
    # A: optional SIDE colour filtering and position-dependent baseline.
    use_color_filter: bool = False
    sat_min: int = 70
    val_min: int = 50
    shadow_hue_tol: int = 5
    shadow_sat_tol: int = 25
    base_x: float = 0.0
    base_y_slope: float = 0.0

    @classmethod
    def from_config(cls, side_cal: dict, layer_cfg: dict | None = None) -> LayerConfig:
        """보정 파일의 side 섹션 + default.yaml 의 layer 섹션 → LayerConfig."""
        layer_cfg = layer_cfg or {}
        return cls(
            base_y=float(side_cal["base_y"]),
            px_per_mm=float(side_cal["px_per_mm"]),
            block_height_mm=float(side_cal["block_height_mm"]),
            tolerance_mm=float(side_cal["tolerance_mm"]),
            diff_thresh=int(layer_cfg.get("diff_thresh", cls.diff_thresh)),
            min_area_px=int(layer_cfg.get("min_area_px", cls.min_area_px)),
            kernel_px=int(layer_cfg.get("kernel_px", cls.kernel_px)),
            min_height_mm=layer_cfg.get("min_height_mm", cls.min_height_mm),
        )


@dataclass
class LayerResult:
    layer: int | None
    height_mm: float | None
    bbox: tuple[int, int, int, int] | None
    reason: str


def classify_height(
    height_mm: float,
    cfg: LayerConfig,
) -> int | None:
    """Classify the measured top height."""

    error1 = abs(height_mm - cfg.block_height_mm)

    error2 = abs(height_mm - 2 * cfg.block_height_mm)

    if error1 <= cfg.tolerance_mm:
        return 1

    if error2 <= cfg.tolerance_mm:
        return 2

    return None


def estimate_layer(
    ref_frame: np.ndarray,
    cur_frame: np.ndarray,
    cfg: LayerConfig,
    roi: tuple[int, int, int, int] | None = None,
) -> LayerResult:
    """Estimate the layer of a newly placed block."""

    if cfg.px_per_mm <= 0:
        raise ValueError("Invalid pixel scale")

    if ref_frame.shape != cur_frame.shape:
        raise ValueError("Frame sizes must match")

    diff = cv2.absdiff(ref_frame, cur_frame)

    diff = np.max(diff, axis=2)

    mask = (diff >= cfg.diff_thresh).astype(np.uint8) * 255

    if cfg.use_color_filter:
        ref_hsv = cv2.cvtColor(
            ref_frame, cv2.COLOR_BGR2HSV
        ).astype(np.int16)

        cur_hsv = cv2.cvtColor(
            cur_frame, cv2.COLOR_BGR2HSV
        ).astype(np.int16)

        h = cur_hsv[..., 0]
        s = cur_hsv[..., 1]
        v = cur_hsv[..., 2]

        red = (h <= 12) | (h >= 165)
        blue = (h >= 90) & (h <= 135)
        yellow = (h >= 15) & (h <= 35)

        color_mask = (
            (red | blue | yellow)
            & (s >= cfg.sat_min)
            & (v >= cfg.val_min)
        )

        hue_diff = np.abs(
            ref_hsv[..., 0] - h
        )

        hue_diff = np.minimum(
            hue_diff, 180 - hue_diff
        )

        sat_diff = np.abs(
            ref_hsv[..., 1] - s
        )

        same_color = (
            (hue_diff <= cfg.shadow_hue_tol)
            & (sat_diff <= cfg.shadow_sat_tol)
            & (ref_hsv[..., 1] >= cfg.sat_min)
            & (ref_hsv[..., 2] >= cfg.val_min)
        )

        valid = color_mask & ~same_color

        mask = cv2.bitwise_and(
            mask,
            valid.astype(np.uint8) * 255,
        )

    if roi is not None:
        x0, y0, x1, y1 = roi

        roi_mask = np.zeros_like(mask)
        roi_mask[y0:y1, x0:x1] = 255

        mask = cv2.bitwise_and(mask, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.kernel_px, cfg.kernel_px))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if n <= 1:
        return LayerResult(None, None, None, "no_change")

    candidates = np.arange(1, n)

    if cfg.min_height_mm is not None:
        # 블록 윗변은 판 표면보다 위 → 윗변이 판 근처·아래인 덩어리(그림자, 노출 변화)는 버림
        local_bases = cfg.base_y + cfg.base_y_slope * (
            stats[candidates, cv2.CC_STAT_LEFT] - cfg.base_x
        )
        tops_mm = (local_bases - stats[candidates, cv2.CC_STAT_TOP]) / cfg.px_per_mm
        candidates = candidates[tops_mm >= cfg.min_height_mm]

        if candidates.size == 0:
            return LayerResult(None, None, None, "no_block_above_plate")

    index = int(candidates[np.argmax(stats[candidates, cv2.CC_STAT_AREA])])

    area = stats[index, cv2.CC_STAT_AREA]

    if area < cfg.min_area_px:
        return LayerResult(None, None, None, "small_region")

    x, y, w, h = map(int, stats[index, :4])

    local_base_y = cfg.base_y + cfg.base_y_slope * (x - cfg.base_x)
    height_mm = (local_base_y - y) / cfg.px_per_mm

    layer = classify_height(height_mm, cfg)

    if layer is None:
        reason = "uncertain_height"
    else:
        reason = "ok"

    return LayerResult(
        layer,
        float(height_mm),
        (x, y, w, h),
        reason,
    )


# ── 상단 '겹침 규칙' (측면 없이 층 정하기) ─────────────────────────────
# 블록은 레고판에 끼우므로 공중에 뜰 수 없다:
# 새 블록이 이미 확정된 1층 블록 위에 겹치면 2층, 빈 판 위면 1층.


def overlap_fraction(
    mask: np.ndarray,
    footprints_mm: list[tuple[float, float, float, float]],
    px_per_mm: float,
    margin_mm: float,
) -> float:
    """펴진 영상의 블록 마스크 중 확정 블록 발자국(x0,y0,x1,y1 mm) 안에 든 비율."""
    m = mask.astype(bool)
    total = int(m.sum())
    if total == 0:
        return 0.0
    inside = np.zeros_like(m)
    h, w = m.shape
    for x0, y0, x1, y1 in footprints_mm:
        u0, v0 = round((x0 + margin_mm) * px_per_mm), round((y0 + margin_mm) * px_per_mm)
        u1, v1 = round((x1 + margin_mm) * px_per_mm), round((y1 + margin_mm) * px_per_mm)
        inside[max(0, v0) : min(h, v1), max(0, u0) : min(w, u1)] = True
    return float((m & inside).sum() / total)


def layer_from_overlap(fraction: float, min_overlap: float) -> int:
    """겹침 비율 → 층 (min_overlap 이상이면 2층)."""
    return 2 if fraction >= min_overlap else 1


def combine_layers(source: str, side: int | None, top: int | None) -> tuple[int | None, str]:
    """설정 layer.source 에 따라 측면·상단 결과 합치기 → (층, 이유).

    side: 측면만 / top: 상단만 / both: 둘 다 있으면 같아야 확정, 측면이 모르면 상단으로.
    """
    if source == "side":
        return side, "side" if side is not None else "side_unknown"
    if source == "top":
        return top, "top" if top is not None else "top_unknown"
    if source != "both":
        raise ValueError(f"Unknown layer.source: {source}")
    if top is None:
        return side, "side_only" if side is not None else "both_unknown"
    if side is None:
        return top, "top_only"
    if side == top:
        return top, "agree"
    return None, "layer_conflict"


# --- Embedded automatic calibration (A) ---
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import cv2
import numpy as np



@dataclass(frozen=True)
class CalibrationConfig:
    reference_base_x: float = 1200.0
    reference_base_y: float = 470.0
    reference_edge_y: float = 560.190
    px_per_mm: float = 3.4

    frame_width: int = 1920
    frame_height: int = 1080

    green_lower: Tuple[int, int, int] = (35, 70, 45)
    green_upper: Tuple[int, int, int] = (90, 255, 255)

    min_plate_width: int = 300
    min_plate_area: int = 10000
    min_edge_points: int = 100
    max_fit_rmse_px: float = 3.0

    roi_pad_x: int = 30
    roi_pad_top: int = 180
    roi_pad_bottom: int = 30


@dataclass(frozen=True)
class PlateDetection:
    bbox: Tuple[int, int, int, int]
    roi: Tuple[int, int, int, int]
    edge_y: float
    slope: float
    intercept: float
    rmse_px: float


@dataclass(frozen=True)
class CalibrationResult:
    config: Optional[LayerConfig] = None
    plate: Optional[PlateDetection] = None
    offset_y: Optional[float] = None
    reason: str = "pending"

    @property
    def ok(self) -> bool:
        if self.config is None:
            return False

        if self.plate is None:
            return False

        return self.reason == "ok"

    @property
    def roi(self):
        if self.plate is None:
            return None

        return self.plate.roi


def detect_plate(
    frame: np.ndarray,
    cfg: CalibrationConfig
):
    if frame is None:
        return None, "invalid_frame"

    if not isinstance(frame, np.ndarray):
        return None, "invalid_frame"

    if frame.size == 0:
        return None, "invalid_frame"

    if frame.ndim != 3 or frame.shape[2] != 3:
        return None, "invalid_frame"

    if frame.dtype != np.uint8:
        return None, "invalid_frame_dtype"

    frame_h, frame_w = frame.shape[:2]

    if frame_w != cfg.frame_width:
        return None, "unsupported_resolution"

    if frame_h != cfg.frame_height:
        return None, "unsupported_resolution"

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        cfg.green_lower,
        cfg.green_upper
    )

    kernel = np.ones((7, 7), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    if n <= 1:
        return None, "plate_not_found"

    idx = 1 + np.argmax(stats[1:, 4])

    x, y, w, h, area = [
        int(v) for v in stats[idx]
    ]

    if w < cfg.min_plate_width:
        return None, "plate_too_small"

    if area < cfg.min_plate_area:
        return None, "plate_too_small"

    xs = []
    ys = []

    start_x = x + w // 10
    end_x = x + w * 9 // 10

    for col in range(start_x, end_x):

        pixels = np.flatnonzero(
            labels[:, col] == idx
        )

        if len(pixels) > 0:
            xs.append(col)
            ys.append(int(pixels[-1]))

    if len(xs) < cfg.min_edge_points:
        return None, "insufficient_edge_points"

    slope, intercept = np.polyfit(xs, ys, 1)

    edge_y = (
        slope * cfg.reference_base_x
        + intercept
    )

    predicted = (
        slope * np.array(xs)
        + intercept
    )

    rmse = np.sqrt(
        np.mean(
            (np.array(ys) - predicted) ** 2
        )
    )

    if not np.isfinite(rmse):
        return None, "invalid_edge_fit"

    if rmse > cfg.max_fit_rmse_px:
        return None, "unreliable_edge_fit"

    roi_x1 = max(
        0,
        x - cfg.roi_pad_x
    )

    roi_y1 = max(
        0,
        y - cfg.roi_pad_top
    )

    roi_x2 = min(
        frame_w,
        x + w + cfg.roi_pad_x
    )

    roi_y2 = min(
        frame_h,
        y + h + cfg.roi_pad_bottom
    )

    plate = PlateDetection(
        bbox=(x, y, w, h),
        roi=(
            roi_x1,
            roi_y1,
            roi_x2,
            roi_y2
        ),
        edge_y=round(float(edge_y), 3),
        slope=round(float(slope), 6),
        intercept=float(intercept),
        rmse_px=round(float(rmse), 3)
    )

    return plate, "ok"


def calibrate_layer(
    frame: np.ndarray,
    base_config: Optional[LayerConfig] = None,
    calibration_config: Optional[CalibrationConfig] = None
) -> CalibrationResult:

    if calibration_config is None:
        calibration_config = CalibrationConfig()

    cfg = calibration_config

    values = [
        cfg.reference_base_x,
        cfg.reference_base_y,
        cfg.reference_edge_y,
        cfg.px_per_mm,
        cfg.max_fit_rmse_px
    ]

    if not np.all(np.isfinite(values)):
        return CalibrationResult(
            reason="invalid_calibration_config"
        )

    if cfg.px_per_mm <= 0:
        return CalibrationResult(
            reason="invalid_scale"
        )

    if cfg.max_fit_rmse_px <= 0:
        return CalibrationResult(
            reason="invalid_calibration_config"
        )

    if base_config is None:
        base_config = LayerConfig(
            base_y=cfg.reference_base_y,
            px_per_mm=cfg.px_per_mm
        )

    plate, reason = detect_plate(
        frame,
        cfg
    )

    if plate is None:
        return CalibrationResult(
            reason=reason
        )

    offset_y = (
        plate.edge_y
        - cfg.reference_edge_y
    )

    base_y = (
        cfg.reference_base_y
        + offset_y
    )

    layer_config = replace(
        base_config,
        base_x=cfg.reference_base_x,
        base_y=round(base_y, 3),
        base_y_slope=plate.slope,
        px_per_mm=cfg.px_per_mm,
        use_color_filter=True
    )

    return CalibrationResult(
        config=layer_config,
        plate=plate,
        offset_y=round(offset_y, 3),
        reason="ok"
    )


class V4HandGate:
    """Causal port of B's v3 + FAST v4 candidate experiment.

    TOP-only timing signals; SIDE/union safety remains an integration veto.
    Independent HSV reference follows the original v3 candidate stream, not A/C
    approval. A/C's actual assembly reference is untouched.
    """
    def __init__(self, roi, max_gap_s=.15):
        from collections import deque
        self.roi = tuple(roi)
        self.max_gap_s = max_gap_s
        self.baseline = None
        self.recent = deque(maxlen=8)
        self.last_t = None
        self.last_fast = -10**9
        self.last_emit = None
        self.episode = 0
        self.last_emit_episode = None
        self._reset_activity()

    def _reset_activity(self):
        self.state = 'READY'
        self.last_hand = self.last_active = None
        self.stable = self.cooldown = self.motion_streak = self.quiet_run = 0
        self.armed = False
        self.pending_fast = None
        self.recent.clear()
        self.prev_raw = False

    def color_mask(self, image):
        x1,y1,x2,y2 = self.roi
        crop = image[y1:y2, x1:x2]
        if not crop.size:
            raise ValueError('Empty B v4 TOP ROI')
        hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (5,5), 0), cv2.COLOR_BGR2HSV)
        h,s,v = cv2.split(hsv)
        red = ((h < 14) | (h > 169)) & (s > 65) & (v > 55)
        blue = (h > 92) & (h < 136) & (s > 65) & (v > 45)
        yellow = (h > 14) & (h < 42) & (s > 60) & (v > 70)
        return cv2.morphologyEx((red | blue | yellow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5,5),np.uint8))

    def update(self, t_s, raw, moving, image, safe):
        # Result interface matches gate.GateResult; extra fields for audit CSV.
        t = round(t_s * 1000)
        if self.last_t is not None and t <= self.last_t:
            raise ValueError('B v4 timestamps must increase')
        if self.last_t is not None and t - self.last_t > self.max_gap_s * 1000:
            self._reset_activity()
        self.last_t = t
        mask = self.color_mask(image)
        if self.baseline is None:
            self.baseline = mask.copy()
        change = float(np.mean(mask != self.baseline))
        self.change_ratio = change
        raw, moving = bool(raw), bool(moving)
        # New hand episode only after prior event; prevents duplicate v3/FAST
        # while retaining a new physical action within the 1 s dedup window.
        if raw and not self.prev_raw and self.last_emit is not None:
            self.episode += 1
        self.prev_raw = raw
        if raw:
            self.last_hand = t
        held = self.last_hand is not None and t - self.last_hand <= 700
        active = held or moving
        self.motion_streak = self.motion_streak + 1 if moving else 0
        v3 = False
        if self.state == 'READY':
            if held or self.motion_streak >= 3:
                self.state, self.stable = 'WORK_ACTIVE', 0
        elif self.state == 'WORK_ACTIVE':
            if not active:
                self.state, self.stable = 'STABILIZING', 1
        elif self.state == 'STABILIZING':
            if active:
                self.state, self.stable = 'WORK_ACTIVE', 0
            else:
                self.stable += 1
                if self.stable >= 10:
                    v3 = change >= .010
                    self.state, self.cooldown, self.stable = 'COOLDOWN', 0, 0
        elif self.state == 'COOLDOWN':
            if held or self.motion_streak >= 3:
                self.state, self.last_active, self.stable = 'DEFERRED_WORK', t, 0
            else:
                self.cooldown = self.cooldown + 1 if not active else 0
                if self.cooldown >= 5:
                    self.state, self.motion_streak = 'READY', 0
        elif self.state == 'DEFERRED_WORK':
            if active:
                self.last_active, self.stable = t, 0
            elif self.last_active is not None and t - self.last_active >= 300:
                self.stable += 1
                if self.stable >= 10:
                    v3 = change >= .010
                    self.state, self.cooldown, self.stable = 'COOLDOWN', 0, 0
        if v3:
            self.baseline = mask.copy()
        self.recent.append(int(raw))
        self.quiet_run = 0 if moving else self.quiet_run + 1
        if sum(self.recent) >= 3:
            self.armed = True
        fast = False
        reason = 'wait'
        # Confirm all frames from proposal through first frame >=180 ms later.
        if self.pending_fast is not None:
            p = self.pending_fast
            p['motion'] += int(moving)
            p['tail'].append(int(moving))
            p['tail'] = p['tail'][-3:]
            if raw or p['motion'] > 1:
                self.pending_fast = None
                reason = 'FAST_REJECT_HAND_OR_MOTION'
            elif t - p['t'] >= 180:
                fast = not any(p['tail']) and change >= .010
                self.pending_fast = None
                reason = 'FAST_CONFIRMED' if fast else 'FAST_REJECT_TAIL_OR_CHANGE'
        if (self.pending_fast is None and self.armed and self.last_hand is not None
            and not raw and t - self.last_hand >= 230 and self.quiet_run >= 5
            and t - self.last_fast >= 700 and change >= .010
            and self.state in {'WORK_ACTIVE','STABILIZING','DEFERRED_WORK'}):
            self.pending_fast = {'t':t, 'motion':int(moving), 'tail':[int(moving)]}
            self.armed = False
            self.recent.clear()
            self.last_fast = t
            reason = 'FAST_PROPOSED'
        candidate = 'FAST+V3' if fast and v3 else 'FAST' if fast else 'V3' if v3 else ''
        if candidate:
            # Offline v4 matches future candidates too; online uses causal dedup.
            duplicate = (self.last_emit is not None and t-self.last_emit <= 1000
                         and self.last_emit_episode == self.episode)
            if duplicate:
                reason = 'DEDUP_' + candidate
            elif not safe:
                reason = 'SAFETY_VETO_' + candidate
            else:
                self.last_emit, self.last_emit_episode = t, self.episode
                self.reason = candidate
                return V4Result('JUDGE_REQUEST', True, reason=candidate)
        self.reason = reason
        ui = 'HAND_IN' if raw else 'IDLE' if self.state == 'READY' else 'SETTLING'
        return V4Result(ui, reason=reason)


@dataclass(frozen=True)
class V4Result:
    state: str
    request: bool = False
    quiet_s: float = 0.0
    reason: str = ''


def v4_self_test():
    blank = np.zeros((100,100,3), np.uint8)
    changed = blank.copy(); changed[20:60,20:60] = (0,0,255)
    def run(reappear=False, change=True, veto=False):
        g = V4HandGate((0,0,100,100))
        events, reasons = [], []
        for i in range(70):
            t = i/30
            raw = 1 <= i <= 6 or (reappear and 15 <= i <= 18)
            im = changed if change and i>=7 else blank
            r = g.update(t, raw, False, im, not raw and not veto)
            if r.request: events.append((i,r.reason))
            reasons.append(r.reason)
        return events,reasons
    e,r = run(); assert len(e)==1 and e[0][1]=='FAST', (e,r)
    assert any(x.startswith('DEDUP_V3') for x in r), r
    e,r = run(reappear=True); assert 'FAST_REJECT_HAND_OR_MOTION' in r and all(i>18 for i,_ in e)
    assert run(change=False)[0] == []
    assert run(veto=True)[0] == []
    print('HAND V4 SELF TEST OK: FAST, V3 dedup, hand return, no change, safety veto')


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


def retry_action(can_accept, no_change, guard_clear, interrupted):
    """Never promote a reference on an unresolved or interrupted observation."""
    if interrupted or not guard_clear:
        return "hold_and_retry"
    if can_accept:
        return "simulated_accept"
    if no_change:
        return "keep_reference_no_change"
    return "hold_and_retry"


def change_guard(ref_rect, cur_rect, observe):
    """Reuse A's directional detector; reverse flags possible accepted loss.
    Residual check flags a second disconnected addition. Neither proves integrity.
    The candidate mask is taken from the same rectified coordinate system.
    """
    if ref_rect is None or cur_rect is None or ref_rect.shape != cur_rect.shape:
        return "board_unavailable"
    if observe(cur_rect, ref_rect) is not None:
        return "reverse_change_review"
    primary = observe(ref_rect, cur_rect)
    if primary is None:
        return "clear"
    if primary.region.touches_edge:
        return "edge_review"
    mask = primary.region.mask.astype(bool)
    if mask.shape != cur_rect.shape[:2] or not mask.any():
        return "mask_review"
    residual = cur_rect.copy()
    residual[mask] = ref_rect[mask]
    if observe(ref_rect, residual) is not None:
        return "extra_change_review"
    return "clear"


def self_test():
    from types import SimpleNamespace as N

    from assembleguide.verify.placement import can_advance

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
    # Retry sequence: accept first, reject next, retry same reference, then accept.
    accepted = 0
    ref = 0
    for ok, nc, guard, intr, index, expected_state in [
        (True, False, True, False, 10, (1, 10)),
        (False, False, True, False, 20, (1, 10)),
        (True, False, False, False, 30, (1, 10)),
        (False, True, True, False, 40, (1, 10)),
        (True, False, True, True, 50, (1, 10)),
        (True, False, True, False, 60, (2, 60)),
    ]:
        if retry_action(ok, nc, guard, intr) == "simulated_accept":
            accepted += 1
            ref = index
        assert (accepted, ref) == expected_state
    import numpy as np

    def fake_observe(ref, cur):
        mask = (cur > ref).any(axis=-1)
        if not mask.any():
            return None
        # test double emits first connected component (each active pixel separate here)
        coords = np.argwhere(mask)
        m = np.zeros_like(mask)
        m[tuple(coords[0])] = True
        return N(region=N(mask=m, touches_edge=False))

    empty = np.zeros((4, 4, 3), dtype=np.uint8)
    one = empty.copy()
    one[1, 1] = 100
    two = one.copy()
    two[3, 3] = 100
    assert change_guard(empty, one, fake_observe) == "clear"
    assert change_guard(one, empty, fake_observe) == "reverse_change_review"
    assert change_guard(empty, two, fake_observe) == "extra_change_review"
    assert change_guard(one, one, fake_observe) == "clear"
    assert change_guard(None, one, fake_observe) == "board_unavailable"
    print("SELF TEST OK: 20 checks (window, retry, reference retention, change guard)")


class StageTimes:
    def __init__(self):
        self.seconds = Counter()
        self.calls = Counter()

    @contextmanager
    def measure(self, name):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - t
            self.calls[name] += 1

    def report(self):
        return {
            k: {"seconds": v, "calls": self.calls[k], "mean_ms": 1000 * v / self.calls[k]}
            for k, v in sorted(self.seconds.items(), key=lambda kv: -kv[1])
        }

    def call(self, name, func, *args, **kwargs):
        with self.measure(name):
            return func(*args, **kwargs)

    def iterate(self, source):
        it = iter(source)
        while True:
            try:
                with self.measure("video_decode_pair"):
                    pair = next(it)
            except StopIteration:
                return
            yield pair


def hand_frame(frame, max_side):
    if not max_side:
        return frame
    import cv2

    h, w = frame.image.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / max(h, w)
    return replace(
        frame,
        image=cv2.resize(
            frame.image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        ),
    )


@contextmanager
def parallel_hand_detectors(factory, model):
    """TOP on calling thread, SIDE on a dedicated single worker.

    Create, invoke and close each MediaPipe tracker on its own thread.
    Wait for both views of a pair before advancing, so no frame reordering.
    Exceptions propagate; never replace a failed detection with no-hand.
    """
    with (
        ExitStack() as top_stack,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="side-hand") as worker,
    ):
        top = factory(top_stack, model)
        side_stack = ExitStack()
        try:
            side = worker.submit(factory, side_stack, model).result()

            def detect(top_frame, side_frame):
                side_future = worker.submit(side.detect, side_frame)
                try:
                    tr = top.detect(top_frame)
                finally:
                    wait([side_future])
                return tr, side_future.result()

            yield detect
        finally:
            # Queued after any in-flight SIDE inference, even on interrupt.
            worker.submit(side_stack.close).result()


def parallel_self_test():
    import threading

    barrier = threading.Barrier(2, timeout=5)
    created, closed = [], []

    class Fake:
        def __init__(self, stack, model):
            self.owner = threading.get_ident()
            self.frames = []
            self.role = len(created)
            created.append(self)

            def close():
                assert threading.get_ident() == self.owner
                closed.append(self.role)

            stack.callback(close)

        def detect(self, frame):
            assert threading.get_ident() == self.owner
            self.frames.append(frame)
            barrier.wait()
            if frame == "fail":
                raise RuntimeError("injected detector failure")
            return frame, self.role

    with parallel_hand_detectors(Fake, None) as detect:
        assert detect(1, 11) == ((1, 0), (11, 1))
        assert detect(2, 12) == ((2, 0), (12, 1))
        assert created[0].owner != created[1].owner
        try:
            detect(3, "fail")
        except RuntimeError as exc:
            assert str(exc) == "injected detector failure"
        else:
            raise AssertionError("SIDE error must propagate")
    assert created[0].frames == [1, 2, 3] and created[1].frames == [11, 12, "fail"]
    assert sorted(closed) == [0, 1]
    print("PARALLEL SELF TEST OK: overlap, thread ownership, ordering, error propagation, cleanup")


def should_render(snapshot, preview, n, stride):
    return snapshot or (preview and n % stride == 0)


def compare_runs(old, new):
    keys = (
        "request_id",
        "step_before",
        "step_after",
        "reference_top_before",
        "reference_top_after",
        "samples",
        "votes",
        "verdict",
        "errors",
        "window_stop",
        "guard_review",
        "action",
        "assembly_verdict",
    )

    def rows(p):
        with (p / "step_verdicts.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def load(p):
        return json.loads((p / "realtime_summary.json").read_text(encoding="utf-8-sig"))

    a, b = rows(old), rows(new)
    x, y = load(old), load(new)
    diffs = []
    for i in range(max(len(a), len(b))):
        if i >= len(a) or i >= len(b):
            diffs.append({"row": i + 1, "reason": "missing row"})
            continue
        d = {k: [a[i].get(k), b[i].get(k)] for k in keys if a[i].get(k) != b[i].get(k)}
        for k in ("request_time_s", "decision_video_time_s"):
            av, bv = a[i].get(k), b[i].get(k)
            if av != bv and (not av or not bv or abs(float(av) - float(bv)) > 1e-6):
                d[k] = [av, bv]
        if d:
            diffs.append({"row": i + 1, "differences": d})
    summary_keys = (
        "video_pair",
        "processed_pairs",
        "requests",
        "simulated_accepted_steps",
        "counts",
        "side_offset_s",
        "plate_surface_z_mm",
        "initial_pair",
        "calibration_status",
        "assembly_verdict",
    )
    sd = {k: [x.get(k), y.get(k)] for k in summary_keys if x.get(k) != y.get(k)}
    complete = all(z.get("stop_reason") == "eof" and z.get("error") is None for z in (x, y))
    fps0, fps1 = x.get("processed_pairs_per_second"), y.get("processed_pairs_per_second")
    result = dict(
        completed_both=complete,
        decision_trace_equal=complete and not diffs and not sd,
        summary_differences=sd,
        decision_differences=diffs,
        baseline_fps=fps0,
        new_fps=fps1,
        speedup=fps1 / fps0 if fps0 and fps1 else None,
        limitation="Same trace on this recording is not proof of general accuracy or live performance.",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


WINDOW = "AssembleGuide | demo"
VIEW_W, VIEW_H = 1280, 800
TOP_BOX = (32, 118, 544, 382)
DEFAULT_VIEW_SIZE = (1600, 1000)
BUTTONS = {
    "pause": (400, 737, 550, 782),
    "restart": (565, 737, 715, 782),
    "stop": (730, 737, 880, 782),
    "blink": (1080, 737, 1256, 782),
}


def dpi_aware():
    """Avoid Windows bitmap scaling; must run before creating any windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def view_size_for(width, height):
    scale = min(width / VIEW_W, height / VIEW_H, 2.0)
    # Keep the original 8:5 aspect ratio with integer pixel dimensions.
    units = max(1, round(scale * 160))
    return 8 * units, 5 * units


class DisplayCV:
    """Draw UI primitives at native display resolution, in logical coordinates."""

    def __init__(self, canvas):
        import cv2

        self.cv = cv2
        self.s = canvas.shape[1] / VIEW_W

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def pt(self, p):
        return tuple(round(v * self.s) for v in p)

    def thick(self, t):
        return max(1, round(t * self.s)) if t > 0 else t

    def rectangle(self, im, p, q, c, t=1, *a, **kw):
        return self.cv.rectangle(im, self.pt(p), self.pt(q), c, self.thick(t), *a, **kw)

    def circle(self, im, p, r, c, t=1, *a, **kw):
        return self.cv.circle(im, self.pt(p), max(1, round(r * self.s)), c, self.thick(t), *a, **kw)

    def line(self, im, p, q, c, t=1, *a, **kw):
        return self.cv.line(im, self.pt(p), self.pt(q), c, self.thick(t), *a, **kw)

    def arrowedLine(self, im, p, q, c, t=1, *a, **kw):
        return self.cv.arrowedLine(im, self.pt(p), self.pt(q), c, self.thick(t), *a, **kw)

    def ellipse(self, im, p, axes, angle, start, end, c, t=1, *a, **kw):
        return self.cv.ellipse(
            im, self.pt(p), self.pt(axes), angle, start, end, c, self.thick(t), *a, **kw
        )

    def fillConvexPoly(self, im, pts, c, *a, **kw):
        import numpy as np

        return self.cv.fillConvexPoly(im, np.rint(pts * self.s).astype(np.int32), c, *a, **kw)

    def putText(self, im, text, p, font, sz, c, t=1, *a, **kw):
        return self.cv.putText(im, text, self.pt(p), font, sz * self.s, c, self.thick(t), *a, **kw)

    def getTextSize(self, text, font, sz, t):
        (w, h), base = self.cv.getTextSize(text, font, sz * self.s, self.thick(t))
        return (round(w / self.s), round(h / self.s)), round(base / self.s)


def rounded_rect(canvas, x, y, w, h, color, radius=10):
    cv2 = DisplayCV(canvas)
    r = max(0, min(radius, w // 2, h // 2))
    cv2.rectangle(canvas, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(canvas, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(canvas, (cx, cy), r, color, -1, cv2.LINE_AA)


def fit_rect(shape, box):
    h, w = shape[:2]
    x, y, bw, bh = box
    scale = min(bw / w, bh / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return x + (bw - nw) // 2, y + (bh - nh) // 2, nw, nh


def warning_kind(held, verdict, tracked, target):
    if not (held and tracked and target is not None):
        return None
    if verdict.startswith("WRONG_") or verdict == "MULTIPLE_ERRORS":
        return "wrong"
    return "review"


def warning_polygon(frame, pose, target, camera, height, z, max_error, stud_mm=16.0):
    """UI-only projection, following geometry.render_guidance's 3D/2D fallback."""
    import cv2
    import numpy as np

    if target is None or not pose.ok or pose.stale:
        return None, None
    pose3d = None
    poly = None
    if camera is not None:
        from assembleguide.ar.overlay3d import placement_polygon_3d
        from assembleguide.board.pose3d import estimate_pose3d

        pose3d = estimate_pose3d(frame, camera)
        err = pose3d.reprojection_error_px
        if pose3d.ok and err is not None and np.isfinite(err) and err <= max_error:
            try:
                poly = placement_polygon_3d(
                    target, pose3d, camera, block_height_mm=height, plate_surface_z_mm=z
                )
            except ValueError:
                pass
    if poly is None:
        x, y, sx, sy = target.x, target.y, target.sx, target.sy
        mm = np.float32([[x, y], [x + sx, y], [x + sx, y + sy], [x, y + sy]]) * stud_mm
        try:
            poly = cv2.perspectiveTransform(mm.reshape(1, -1, 2), np.linalg.inv(pose.H))[0]
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            return None, pose3d
    poly = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(poly) < 3 or not np.isfinite(poly).all():
        return None, pose3d
    return poly, pose3d


def warning_color(kind, seconds, blink=True):
    if kind == "wrong":
        return (38, 45, 255) if not blink or int(seconds * 2) % 2 == 0 else (24, 29, 148)
    if kind == "review":
        return (42, 170, 255)
    return None


class TargetStrokeCV:
    """Isolated cv2 facade for the existing A overlay. Change only the color
    argument of a matching target outline, never thickness, points or line type.
    No global cv2 monkey patch; other threads / inference are unaffected.
    """

    def __init__(self, polygon, color):
        import cv2
        import numpy as np

        self.cv = cv2
        self.poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
        self.color = color
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def matches(self, points):
        import numpy as np

        p = np.asarray(points, dtype=float).reshape(-1, 2)
        q = self.poly
        if len(p) == len(q) + 1 and np.linalg.norm(p[0] - p[-1]) <= 2.0:
            p = p[:-1]
        if len(p) != len(q):
            return False
        # Tolerate integer truncation and reversed / cyclic vertex ordering.
        for v in (q, q[::-1]):
            for shift in range(len(q)):
                if np.max(np.abs(p - np.roll(v, shift, axis=0))) <= 2.5:
                    return True
        return False

    def edge_matches(self, p1, p2):
        import numpy as np

        p = np.asarray([p1, p2], dtype=float)
        q = self.poly
        return any(
            np.max(np.abs(p - v)) <= 2.5 or np.max(np.abs(p - v[::-1])) <= 2.5
            for v in (np.asarray([q[i], q[(i + 1) % len(q)]]) for i in range(len(q)))
        )

    def polylines(self, img, pts, isClosed, color, thickness=1, lineType=8, shift=0):
        import numpy as np

        if isClosed and thickness > 0:
            # Each original contour keeps its original coordinates, width and AA.
            contours = list(pts) if not (isinstance(pts, np.ndarray) and pts.ndim == 2) else [pts]
            matched = [self.matches(np.asarray(p, dtype=float) / (1 << shift)) for p in contours]
            if any(matched):
                for p, hit in zip(contours, matched):
                    self.hits += int(hit)
                    self.cv.polylines(
                        img, [p], isClosed, self.color if hit else color, thickness, lineType, shift
                    )
                return img
        return self.cv.polylines(img, pts, isClosed, color, thickness, lineType, shift)

    def line(self, img, pt1, pt2, color, thickness=1, lineType=8, shift=0):
        import numpy as np

        if thickness > 0 and self.edge_matches(
            np.asarray(pt1) / (1 << shift), np.asarray(pt2) / (1 << shift)
        ):
            color = self.color
            self.hits += 1
        return self.cv.line(img, pt1, pt2, color, thickness, lineType, shift)

    def rectangle(self, img, pt1, pt2, color, thickness=1, lineType=8, shift=0):
        import numpy as np

        x, y = pt1
        u, v = pt2
        if thickness > 0 and self.matches(
            np.asarray([[x, y], [u, y], [u, v], [x, v]]) / (1 << shift)
        ):
            color = self.color
            self.hits += 1
        return self.cv.rectangle(img, pt1, pt2, color, thickness, lineType, shift)


def clone_with_cv(draw, proxy):
    """Copy the overlay's function globals, including same-module helpers.
    The installed overlay.py itself is never modified.
    """
    from types import FunctionType

    import cv2

    env = dict(draw.__globals__)
    for key, value in tuple(env.items()):
        if value is cv2:
            env[key] = proxy
        elif any(value is getattr(cv2, n) for n in ("polylines", "line", "rectangle")):
            name = next(n for n in ("polylines", "line", "rectangle") if value is getattr(cv2, n))
            env[key] = getattr(proxy, name)
    for key, value in tuple(env.items()):
        if isinstance(value, FunctionType) and value.__globals__ is draw.__globals__:
            fn = FunctionType(
                value.__code__, env, value.__name__, value.__defaults__, value.__closure__
            )
            fn.__kwdefaults__ = value.__kwdefaults__
            env[key] = fn
    fn = FunctionType(draw.__code__, env, draw.__name__, draw.__defaults__, draw.__closure__)
    fn.__kwdefaults__ = draw.__kwdefaults__
    return fn


def render_warning_variant(renderer, frame, obs, target, total, kwargs, polygon, color):
    """Run A's original renderer with its original stroke, changing color only.
    Fail closed to normal guidance if the installed overlay is not compatible.
    """
    from types import FunctionType

    draw = renderer.__globals__.get("draw")
    if not isinstance(draw, FunctionType) or polygon is None:
        return None
    proxy = TargetStrokeCV(polygon, color)
    env = dict(renderer.__globals__)
    env["draw"] = clone_with_cv(draw, proxy)
    fn = FunctionType(
        renderer.__code__, env, renderer.__name__, renderer.__defaults__, renderer.__closure__
    )
    fn.__kwdefaults__ = renderer.__kwdefaults__
    result = fn(frame, obs, target, total, **kwargs)
    return result if proxy.hits else None


def top_display_height(image, raw_shape, pose):
    """Display-only trim of unused lower background; retain board and margin.
    If geometry or renderer shape is uncertain, preserve the complete image.
    """
    import cv2
    import numpy as np

    rh, rw = raw_shape[:2]
    oh, ow = image.shape[:2]
    if not pose.ok or pose.stale or ow != rw or oh < rh:
        return oh
    try:
        mm = np.float32([[[0, 0], [192, 0], [192, 96], [0, 96]]])
        corners = cv2.perspectiveTransform(mm, np.linalg.inv(pose.H))[0]
        if not np.isfinite(corners).all() or corners[:, 1].min() < 0 or corners[:, 1].max() >= rh:
            return oh
        end = max(round(0.70 * rh), round(corners[:, 1].max() + 0.20 * rh)) + (oh - rh)
        return end if end < 0.90 * oh else oh
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return oh


def draw_controls(canvas, paused=False, blink=True, final=False):
    cv2 = DisplayCV(canvas)
    display = canvas.copy()
    names = {
        "pause": "Resume" if paused else "Pause",
        "restart": "Restart",
        "stop": "Close" if final else "Stop",
        "blink": "Flash: ON [B]" if blink else "Flash: OFF [B]",
    }
    for key, (x, y, x2, y2) in BUTTONS.items():
        color = (71, 58, 45) if key != "blink" else (57, 48, 38)
        fg = (240, 237, 232) if not (key == "pause" and final) else (130, 126, 120)
        rounded_rect(display, x, y, x2 - x, y2 - y, color, 8)
        text = names[key]
        sz = 0.60 if key != "blink" else 0.50
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sz, 1)[0][0]
        if key != "blink":
            tx = x + (x2 - x - tw - 25) // 2
            cx = tx + 8
            cy = y + 22
            if key == "pause":
                cv2.circle(display, (cx, cy), 9, fg, 1, cv2.LINE_AA)
                if paused:
                    cv2.fillConvexPoly(
                        display,
                        __import__("numpy").array(
                            [[cx - 3, cy - 5], [cx + 5, cy], [cx - 3, cy + 5]], dtype="int32"
                        ),
                        fg,
                        cv2.LINE_AA,
                    )
                else:
                    for dx in (-2, 2):
                        cv2.line(display, (cx + dx, cy - 4), (cx + dx, cy + 4), fg, 2, cv2.LINE_AA)
            elif key == "restart":
                cv2.ellipse(display, (cx, cy), (8, 8), 0, -70, 235, fg, 1, cv2.LINE_AA)
                cv2.line(display, (cx - 5, cy - 7), (cx - 9, cy - 8), fg, 1, cv2.LINE_AA)
                cv2.line(display, (cx - 9, cy - 8), (cx - 8, cy - 2), fg, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(display, (cx - 6, cy - 6), (cx + 6, cy + 6), fg, 1, cv2.LINE_AA)
            tx += 25
        else:
            tx = x + (x2 - x - tw) // 2
        cv2.putText(display, text, (tx, y + 29), cv2.FONT_HERSHEY_SIMPLEX, sz, fg, 1, cv2.LINE_AA)
    return display


def build_user_view(
    top_image,
    side_image,
    *,
    accepted,
    total,
    target,
    anchored,
    state,
    verdict,
    held,
    review,
    tracked,
    time_s,
    final=False,
    plan=(),
    fps=None,
    view_size=(VIEW_W, VIEW_H),
    design_id="D01",
):
    """Display only; never mutates inference frames or decisions."""
    import numpy as np

    vw, vh = view_size
    canvas = np.full((vh, vw, 3), (40, 30, 23), np.uint8)
    cv2 = DisplayCV(canvas)
    white = (247, 242, 238)
    muted = (194, 181, 164)
    blue = (246, 193, 85)
    green = (140, 211, 105)
    amber = (65, 180, 255)
    red = (96, 96, 255)
    panel_color = (66, 52, 41)
    inset = (53, 43, 33)
    brick_colors = {
        "R": (55, 65, 224),
        "B": (224, 120, 48),
        "Y": (32, 207, 245),
        "G": (82, 165, 65),
    }

    def label(text, x, y, size=0.60, color=white, thick=1):
        cv2.putText(
            canvas, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA
        )

    def panel(x, y, w, h):
        rounded_rect(canvas, x, y, w, h, panel_color, 12)

    def fit(im, box):
        x, y, w, h = fit_rect(im.shape, tuple(round(v * cv2.s) for v in box))
        interpolation = cv2.INTER_AREA if w <= im.shape[1] and h <= im.shape[0] else cv2.INTER_CUBIC
        canvas[y : y + h, x : x + w] = cv2.resize(im, (w, h), interpolation=interpolation)

    def brick(p, x, y, w, h, rotated=False):
        sx, sy = int(p.sx), int(p.sy)
        if rotated:
            sx, sy = sy, sx
        cell = min(w / max(sx, 1), h / max(sy, 1))
        bw, bh = round(sx * cell), round(sy * cell)
        x += int((w - bw) / 2)
        y += int((h - bh) / 2)
        col = brick_colors.get(p.block[0], muted)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), col, -1)
        for j in range(sy):
            for i in range(sx):
                pos = (round(x + (i + 0.5) * cell), round(y + (j + 0.5) * cell))
                rad = max(2, round(cell * 0.30))
                cv2.circle(canvas, pos, rad, tuple(min(255, k + 32) for k in col), -1, cv2.LINE_AA)
                cv2.circle(canvas, pos, rad, tuple(max(0, k - 45) for k in col), 1, cv2.LINE_AA)

    label("AssembleGuide", 24, 41, 1.04, white, 2)
    label(f"{design_id}  /  LIVE CAMERA  /  DIAGNOSTIC", 480, 38, 0.64, amber)
    label(f"{fps:.2f} pairs/s" if fps is not None else "-- pairs/s", 1082, 38, 0.58, muted)
    panel(24, 65, 560, 443)
    panel(600, 65, 656, 284)
    panel(600, 361, 656, 147)
    label("01  TOP / AR GUIDE", 40, 96, 0.69, white, 2)
    label(
        "Board tracked" if tracked else "Board not tracked - guide hidden",
        40,
        117,
        0.48,
        green if tracked else amber,
    )
    fit(top_image, TOP_BOX)
    label("02  SIDE / HEIGHT VIEW", 616, 96, 0.69, white, 2)
    fit(side_image, (616, 108, 624, 229))
    label("03  REQUIRED BLOCK", 616, 386, 0.58, white, 2)
    label("04  TARGET ASSEMBLY", 1000, 386, 0.52, white, 2)
    if target is not None:
        brick(target, 620, 399, 104, 92)
        label(f"STEP {min(accepted+1,total)} / {target.block}", 738, 429, 0.77, blue, 2)
        label(
            (
                f"Grid ({target.x}, {target.y})  L{target.layer}  {target.rot} deg"
                if anchored
                else "Suggested first position"
            ),
            738,
            455,
            0.48,
            muted,
        )
        label("Place one block at a time", 738, 480, 0.48, muted)
    else:
        label("All steps simulated", 622, 451, 0.75, green, 2)
    # Target schematic (12x6 plate), matching TOP camera orientation.
    gx, gy, cell = 1120, 396, 8
    cv2.rectangle(canvas, (gx, gy), (gx + 6 * cell, gy + 12 * cell), (67, 116, 46), -1)
    for p in plan:
        x0 = gx + p.y * cell
        y0 = gy + (12 - p.x - p.sx) * cell
        x1 = x0 + p.sy * cell
        y1 = y0 + p.sx * cell
        col = brick_colors.get(p.block[0], muted)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), col, -1)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (23, 24, 25), 1)
    label("Schematic", 1002, 489, 0.43, muted)
    # Full-width progress cards: completed / current / waiting.
    panel(24, 520, 1232, 106)
    label("Assembly progress", 42, 549, 0.68, white, 2)
    count = f"{accepted} / {total}"
    tw = cv2.getTextSize(count, cv2.FONT_HERSHEY_SIMPLEX, 0.73, 2)[0][0]
    label(count, 1237 - tw, 549, 0.73, white, 2)
    width = 1196 / max(1, total)
    for i in range(total):
        x = 42 + round(i * width)
        end = 42 + round((i + 1) * width) - 7
        col = (64, 87, 37) if i < accepted else (145, 86, 49) if i == accepted else (81, 69, 57)
        rounded_rect(canvas, x, 561, end - x, 52, col, 7)
        cx = (x + end) // 2
        cy = 575
        fg = (176, 225, 155) if i < accepted else (242, 235, 224)
        if i <= accepted:
            cv2.circle(canvas, (cx, cy), 8, fg, 1, cv2.LINE_AA)
            if i < accepted:
                cv2.line(canvas, (cx - 4, cy), (cx - 1, cy + 3), fg, 2, cv2.LINE_AA)
                cv2.line(canvas, (cx - 1, cy + 3), (cx + 4, cy - 4), fg, 2, cv2.LINE_AA)
            else:
                cv2.arrowedLine(
                    canvas, (cx - 4, cy), (cx + 4, cy), fg, 1, cv2.LINE_AA, tipLength=0.45
                )
        else:
            cv2.circle(canvas, (cx, cy), 7, fg, -1, cv2.LINE_AA)
        tag = plan[i].block if i < len(plan) else str(i + 1)
        tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)[0][0]
        label(tag, cx - tw // 2, 602, 0.50, white)
    kind = warning_kind(held, verdict, tracked, target)
    if final:
        heading = "STEPS MATCHED" if state == "COMPLETE" else "SESSION STOPPED"
        hint = (
            "Simulation complete."
            if accepted == total
            else "Unresolved steps remain. Review diagnostic logs."
        )
        tint = green if state == "COMPLETE" and accepted == total else amber
    elif held:
        heading = verdict.replace("_", " ") if kind == "wrong" else "REVIEW / RETRY"
        hint = (
            "Previous step not confirmed. Check it, then lift your hand."
            if "previous_step" in review
            else (
                "Restore last accepted board."
                if "reverse_change" in review
                else (
                    "Remove extra changes; retry one block."
                    if "extra_change" in review
                    else (
                        (
                            f'Move the { {"B":"blue","R":"red","Y":"yellow"}.get(target.block[0],"required") } block to the highlighted target.'
                            if target is not None
                            else "Move block to the highlighted target."
                        )
                        if verdict == "WRONG_POSITION"
                        else (
                            "Use the required block."
                            if verdict == "WRONG_BLOCK"
                            else (
                                "Check the required layer."
                                if verdict == "WRONG_LAYER"
                                else (
                                    "Rotate block to the guided angle."
                                    if verdict == "WRONG_ORIENTATION"
                                    else "Check block, position and height; retry."
                                )
                            )
                        )
                    )
                )
            )
        )
        tint = red if kind == "wrong" else amber
    elif not tracked:
        heading = "BOARD NOT TRACKED"
        hint = "Keep board markers visible."
        tint = amber
    elif target is None:
        heading = "SIMULATED COMPLETION"
        hint = "Full board not independently verified."
        tint = green
    elif state.upper() == "HAND_IN":
        heading = "HAND DETECTED"
        hint = "Move hands away after placing the block."
        tint = blue
    elif state.upper() == "SETTLING":
        heading = "STABILIZING"
        hint = "Keep the board still."
        tint = blue
    elif state.upper() == "JUDGING":
        heading = "CHECKING BLOCK"
        hint = "Wait for the multi-frame decision."
        tint = blue
    elif verdict == "CORRECT":
        heading = "PREVIOUS STEP ACCEPTED"
        hint = "Place the next block and move hands away."
        tint = green
    else:
        heading = "FOLLOW THE GUIDE"
        hint = "Place one block, then move hands away."
        tint = blue
    # Full-width status card, visually separate from controls.
    alert_bg = (
        (44, 39, 65)
        if held and kind == "wrong" and not final
        else (44, 54, 63) if tint == amber else (54, 62, 40) if tint == green else inset
    )
    rounded_rect(canvas, 24, 638, 1232, 82, alert_bg, 10)
    cv2.circle(canvas, (48, 659), 9, tint, 1, cv2.LINE_AA)
    label("!" if tint in (red, amber) else "i", 45, 664, 0.48, tint, 1)
    label(heading, 66, 664, 0.70, tint, 2)
    label(hint, 42, 690, 0.57, white)
    label(f"Last: {verdict}  |  Gate: {state.upper()}", 42, 709, 0.40, muted)
    label(f"Video {time_s:.2f}s", 24, 755, 0.48, muted)
    label("Result: PENDING", 24, 775, 0.43, muted)
    return canvas


class PreviewControls:
    """OpenCV UI only. Pause never feeds extra frames into the AI pipeline."""

    def __init__(self):
        self.paused = False
        self.pause_epoch = 0
        self.blink = True
        self.restart = False
        self.stop = False
        self.canvas = None
        self.alternate = None
        self.kind = None
        self.final = False
        self.signature = None
        self.builder = None
        self.warning_start = time.monotonic()

    def open(self):
        import cv2

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        size = DEFAULT_VIEW_SIZE
        if sys.platform == "win32":
            try:
                import ctypes

                u = ctypes.windll.user32
                size = view_size_for(u.GetSystemMetrics(0) * 0.95, u.GetSystemMetrics(1) * 0.86)
            except (AttributeError, OSError):
                pass
        cv2.resizeWindow(WINDOW, *size)
        cv2.moveWindow(WINDOW, 20, 20)
        cv2.setMouseCallback(WINDOW, self.mouse)

    def mouse(self, event, x, y, flags, param):
        import cv2

        if event != cv2.EVENT_LBUTTONUP or self.canvas is None:
            return
        x = x * VIEW_W / self.canvas.shape[1]
        y = y * VIEW_H / self.canvas.shape[0]
        for key, (x0, y0, x1, y1) in BUTTONS.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.action(key)
                break

    def action(self, key):
        if key == "pause" and not self.final:
            self.paused = not self.paused
            self.pause_epoch += 1
        elif key == "restart":
            self.restart = True
            self.stop = True
        elif key == "stop":
            self.stop = True
        elif key == "blink":
            self.blink = not self.blink

    def native_size(self):
        import cv2

        try:
            _, _, w, h = cv2.getWindowImageRect(WINDOW)
            if w >= 320 and h >= 200:
                return view_size_for(w, h)
        except (AttributeError, cv2.error):
            pass
        return DEFAULT_VIEW_SIZE

    def update(self, canvas, alternate, kind, final=False, builder=None):
        if kind != self.kind:
            self.warning_start = time.monotonic()
        self.canvas, self.alternate, self.kind, self.final = canvas, alternate, kind, final
        self.builder = builder
        if final:
            self.paused = False
        self.signature = None

    def display(self, force=False):
        import cv2

        if self.canvas is None:
            return
        if self.builder is not None and (self.paused or self.final):
            size = self.native_size()
            if size != self.canvas.shape[1::-1]:
                self.canvas, self.alternate = self.builder(size)
                self.signature = None
        elapsed = time.monotonic() - self.warning_start
        # Blink stays static when paused/final, and can be disabled with B.
        animate = self.blink and not self.paused and not self.final
        phase = int(elapsed * 2) % 2 if animate and self.kind == "wrong" else 0
        sig = (phase, self.paused, self.blink, self.final)
        if force or self.signature != sig:
            canvas = self.alternate if phase and self.alternate is not None else self.canvas
            cv2.imshow(WINDOW, draw_controls(canvas, self.paused, self.blink, self.final))
            self.signature = sig

    def poll(self):
        import cv2

        if self.canvas is None:
            return self.stop
        while not self.stop:
            self.display()
            key = cv2.waitKey(50 if self.paused or self.final else 1) & 255
            if key in (ord("q"), ord("Q"), 27):
                self.action("stop")
            elif key == 32:
                self.action("pause")
            elif key in (ord("r"), ord("R")):
                self.action("restart")
            elif key in (ord("b"), ord("B")):
                self.action("blink")
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    self.stop = True
            except cv2.error:
                self.stop = True
            if not (self.paused or self.final):
                break
        return self.stop


def ui_self_test():
    from types import SimpleNamespace as N

    import numpy as np

    top = np.zeros((192, 108, 3), np.uint8)
    side = np.zeros((108, 192, 3), np.uint8)
    target = N(block="B2x2", x=5, y=1, sx=2, sy=2, layer=1, rot=0)
    args = dict(
        accepted=1,
        total=5,
        target=target,
        anchored=True,
        state="idle",
        verdict="CORRECT",
        held=False,
        review="",
        tracked=True,
        time_s=4.0,
        plan=[target],
    )
    good = build_user_view(top, side, **args)
    assert good.shape == (VIEW_H, VIEW_W, 3) and good.dtype == np.uint8
    bad = build_user_view(top, side, **dict(args, held=True, verdict="WRONG_POSITION"))
    assert not np.array_equal(good, bad)
    assert not np.array_equal(
        good,
        build_user_view(top, side, **dict(args, final=True, state="COMPLETE", accepted=5, target=None)),
    )
    assert not top.any() and not side.any()
    assert warning_kind(True, "WRONG_POSITION", True, target) == "wrong"
    assert warning_kind(True, "MULTIPLE_ERRORS", True, target) == "wrong"
    assert warning_kind(True, "UNKNOWN", True, target) == "review"
    assert warning_kind(False, "CORRECT", True, target) is None
    assert warning_kind(True, "WRONG_POSITION", False, target) is None
    assert warning_kind(True, "WRONG_POSITION", True, None) is None
    assert warning_color("wrong", 0) != warning_color("wrong", 0.51)
    assert warning_color("wrong", 0, False) == warning_color("wrong", 0.51, False)
    assert warning_color("review", 0) == warning_color("review", 0.51)
    poly, _ = warning_polygon(top, N(ok=True, stale=False, H=np.eye(3)), target, None, 19.2, 0, 2)
    assert np.allclose(poly, [[80, 16], [112, 16], [112, 48], [80, 48]])
    assert warning_polygon(top, N(ok=False, stale=False), target, None, 19.2, 0, 2) == (None, None)
    # Same source outline, different color arguments; no extra border pixels.
    import cv2

    q = np.int32([[20, 20], [75, 20], [75, 75], [20, 75]])
    original = np.zeros((100, 100, 3), np.uint8)
    bright = original.copy()
    dim = original.copy()
    cv2.polylines(original, [q], True, (255, 255, 0), 2, cv2.LINE_8)
    for im, color in ((bright, warning_color("wrong", 0)), (dim, warning_color("wrong", 0.51))):
        proxy = TargetStrokeCV(q, color)
        proxy.polylines(im, [q], True, (255, 255, 0), 2, cv2.LINE_8)
        assert proxy.hits == 1
        assert np.array_equal(im.any(axis=2), original.any(axis=2))
    assert not np.array_equal(bright, dim)
    assert not np.array_equal(bright, original)
    proxy = TargetStrokeCV(q, warning_color("wrong", 0))
    other = np.zeros_like(original)
    proxy.polylines(other, [q + 10], True, (255, 255, 0), 2, cv2.LINE_8)
    assert proxy.hits == 0
    assert view_size_for(1600, 1000) == (1600, 1000)
    hd = build_user_view(top, side, **args, view_size=(1600, 1000))
    assert hd.shape == (1000, 1600, 3)
    assert draw_controls(hd).shape == hd.shape
    # Test actual native-resolution mouse coordinate mapping.
    ctrl = PreviewControls()
    ctrl.canvas = hd
    ctrl.mouse(cv2.EVENT_LBUTTONUP, round(475 * 1.25), round(760 * 1.25), 0, None)
    assert ctrl.paused
    # Test projection failure preserves full video.
    assert top_display_height(top, top.shape, N(ok=False, stale=False)) == top.shape[0]
    assert not np.array_equal(draw_controls(good, False), draw_controls(good, True))
    c = PreviewControls()
    c.action("pause")
    assert c.paused
    c.action("pause")
    assert not c.paused
    c.action("blink")
    assert not c.blink
    c.action("restart")
    assert c.stop and c.restart
    assert BUTTONS["pause"][0] + BUTTONS["stop"][2] == VIEW_W
    assert all(y >= 730 and y2 < VIEW_H for x, y, x2, y2 in BUTTONS.values())
    assert TOP_BOX[1] + TOP_BOX[3] < 520
    assert not np.array_equal(good[638:720], bad[638:720])
    print("HD UI SELF TEST OK: original-stroke color only, native layout, resize and controls")


def later_step_block(obs, plan, accepted: int) -> bool:
    """K프레임에서 가장 많이 본 블록이 지금 단계 블록이 아니라 뒤 단계 블록인지 (연쇄 오류 방지용)."""
    ids = Counter(o.brick_id for o in obs if o.change_detected and o.brick_id)
    if not ids or accepted >= len(plan):
        return False
    seen = ids.most_common(1)[0][0]
    return seen != plan[accepted].block and seen in {q.block for q in plan[accepted + 1 :]}


def pick_support(meta_rows: list[dict], block_id: str, shots: int) -> list[dict]:
    """D1 meta 행 중 블록의 앞쪽 놓기 shots 번에서 크롭 1장씩 (실험 2 'K번 놓기 등록'과 같은 단위)."""
    picked, seen = [], set()
    for row in meta_rows:
        # Uploaded legacy meta.csv has no placement. Use distinct image paths;
        # this does NOT establish distinct physical placements.
        key = (row.get("placement") or "").strip() or row["path"]
        if row["block_id"] != block_id or key in seen:
            continue
        seen.add(key)
        picked.append(row)
        if len(picked) == shots:
            break
    return picked


def register_blocks(model, blocks: dict, d1_dir: Path, shots: int, read_image) -> dict:
    """현장형 등록: 기존 블록은 미리 등록 파일(load_registry), 나머지(새 블록)는 D1 사진 + 실측 면적.

    → {블록 ID: '등록 방법'}. 실험 2 최종 구성(condition base_full)과 같은 방식.
    """
    done = {name: "registry" for name in model.load_registry()}
    meta = read_d1_meta(d1_dir)
    if not all((r.get("placement") or "").strip() for r in meta):
        print("D1: no complete placement column; selecting distinct image paths, not verified separate placements", flush=True)
    pending = []
    for block_id in blocks:
        if block_id in done:
            continue
        rows = pick_support(meta, block_id, shots)
        if len(rows) != shots:
            raise ValueError(f"{block_id}: D1 등록 사진이 {shots}번 놓기만큼 없음 ({len(rows)})")
        paths = [resolve_d1_image(Path(d1_dir), r["path"]) for r in rows]
        pending.append((block_id, paths, [float(r["area_mm2"]) for r in rows]))
    for block_id, paths, areas in pending:
        images = [read_image(path) for path in paths]
        model.register(block_id, images, areas)
        done[block_id] = f"d1_{shots}shot"
    return done


def session_of(top_path: Path, side_path: Path) -> str:
    """{세션}_TOP.mp4 · {세션}_SIDE.mp4 → 세션 ID. 이름이 짝이 안 맞으면 ValueError."""
    top_path, side_path = Path(top_path), Path(side_path)
    if not top_path.name.endswith("_TOP.mp4"):
        raise ValueError(f"상단 영상 이름은 {{세션}}_TOP.mp4 여야 함: {top_path.name}")
    session = top_path.name.removesuffix("_TOP.mp4")
    if side_path.name != session + "_SIDE.mp4":
        raise ValueError(
            f"측면 영상이 같은 세션이 아님: {side_path.name} (기대 {session}_SIDE.mp4)"
        )
    return session


def load_calibration(path: Path) -> dict:
    """카메라 보정 YAML 읽기."""
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def default_side_offset(cal: dict, session: str) -> float | None:
    """보정 파일 side_offset_s 표에서 세션의 측면 시간 차이(초). 없으면 None."""
    value = (cal.get("side_offset_s") or {}).get(session)
    return None if value is None else float(value)


def initialize_side_layer(initial_side_frame, layer_cfg, layer_settings):
    """Calibrate once from the confirmed empty SIDE frame; never silently fall back."""
    source = layer_settings.get("source", "side")
    if source not in ("side", "top", "both"):
        raise ValueError(f"Unknown layer.source: {source}")
    if source == "top":
        return layer_cfg, {"status": "skipped_top"}
    started = time.perf_counter()
    result = calibrate_layer(initial_side_frame, base_config=layer_cfg)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if not result.ok:
        raise RuntimeError(
            f"Layer calibration failed: {result.reason}. "
            "Check empty green plate, original 1920x1080 SIDE frame and camera setup."
        )
    return result.config, dict(
        status="ok",
        elapsed_ms=elapsed_ms,
        offset_y=result.offset_y,
        plate=asdict(result.plate),
        config=asdict(result.config),
    )


# Camera input and measured-live validation adapted from feat/live-camera/live_camera.py.
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Thread, Condition, Event
import math
import time
import cv2
from assembleguide.common.video_source import Frame, FramePair

@dataclass
class LiveStats:
    top_read: int = 0
    side_read: int = 0
    paired: int = 0
    top_unpaired: int = 0
    side_unpaired: int = 0
    rejected_live: int = 0
    max_host_skew_ms: float = 0.
    max_pair_age_ms: float = 0.


def rotate(im, degrees):
    return cv2.rotate(im, {90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[degrees]) if degrees else im


def choose_pair(top, side, now, max_skew, max_age):
    """Newest available admissible pair; never reuse consumed frame indices."""
    candidates=[(t,s) for t in top for s in side if 0<=now-t.time_s<=max_age and 0<=now-s.time_s<=max_age and abs(t.time_s-s.time_s)<=max_skew]
    return max(candidates,key=lambda p:(min(p[0].time_s,p[1].time_s),-abs(p[0].time_s-p[1].time_s)),default=None)

class LatestCameraSource:
    def __init__(self,top_index,side_index,*,top_rotation=0,side_rotation=0,top_wh=None,side_wh=None,max_skew_ms=40,max_age_ms=250,timeout_s=5,buffer_size=4,capture_factory=None):
        if min(top_index,side_index)<0 or top_index==side_index:raise ValueError('Choose two distinct camera indices')
        if any(r not in (0,90,180,270) for r in (top_rotation,side_rotation)):raise ValueError('Invalid camera rotation')
        if not all(math.isfinite(x) and x>0 for x in (max_skew_ms,max_age_ms,timeout_s)) or buffer_size<1:raise ValueError('Invalid capture settings')
        self.indices=(top_index,side_index);self.rotations=(top_rotation,side_rotation);self.wh=(top_wh,side_wh)
        self.skew=max_skew_ms/1000;self.age=max_age_ms/1000;self.timeout=timeout_s
        self.factory=capture_factory or cv2.VideoCapture;self.stats=LiveStats();self.cv=Condition();self.stop=Event();self.origin=time.monotonic()
        self.buffers=[deque(maxlen=buffer_size),deque(maxlen=buffer_size)];self.threads=[];self.error=None;self.started=False;self.closed=False
        self.used=[-1,-1]
    def _worker(self,k):
        cap=None;name=('TOP','SIDE')[k];idx=0
        try:
            cap=self.factory(self.indices[k])
            if not cap.isOpened():raise RuntimeError(f'{name} Camera {self.indices[k]} cannot open')
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1) # driver may ignore
            if self.wh[k]:
                w,h=self.wh[k]
                if self.rotations[k] in (90,270):w,h=h,w
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,w);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,h)
            while not self.stop.is_set():
                ok,im=cap.read();t=time.monotonic()-self.origin
                if not ok or im is None:raise RuntimeError(f'{name} camera disconnected/read failed')
                im=rotate(im,self.rotations[k])
                if self.wh[k] and tuple(im.shape[1::-1])!=tuple(self.wh[k]):raise RuntimeError(f'{name} calibration resolution mismatch: {im.shape[1::-1]} != {self.wh[k]}')
                with self.cv:
                    self.buffers[k].append(Frame(idx,t,im));idx+=1
                    if k==0:self.stats.top_read+=1
                    else:self.stats.side_read+=1
                    self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                if not self.stop.is_set():self.error=str(exc);self.cv.notify_all()
        finally:
            if cap is not None:cap.release()
    def __enter__(self):
        if self.threads:raise RuntimeError('Source already started')
        for k in range(2):
            t=Thread(target=self._worker,args=(k,),daemon=True,name=f'capture-{k}');self.threads.append(t);t.start()
        return self
    def __iter__(self):
        if self.started or not self.threads:raise RuntimeError('Use one iterator in a context manager')
        self.started=True;return self
    def __next__(self):
        deadline=time.monotonic()+self.timeout
        with self.cv:
            while not self.stop.is_set():
                if self.error:raise RuntimeError(self.error)
                now=time.monotonic()-self.origin
                selected=choose_pair([f for f in self.buffers[0] if f.index>self.used[0]],[f for f in self.buffers[1] if f.index>self.used[1]],now,self.skew,self.age)
                if selected:
                    t,s=selected
                    self.stats.top_unpaired+=t.index-self.used[0]-1;self.stats.side_unpaired+=s.index-self.used[1]-1
                    self.used=[t.index,s.index];self.stats.paired+=1
                    pair=FramePair(t,s,0.)
                    self.stats.max_host_skew_ms=max(self.stats.max_host_skew_ms,abs(pair.skew_ms));self.stats.max_pair_age_ms=max(self.stats.max_pair_age_ms,(now-min(t.time_s,s.time_s))*1000)
                    return pair
                remain=deadline-time.monotonic()
                if remain<=0:
                    self.stats.rejected_live+=1;raise RuntimeError('No fresh paired camera frames (timeout/skew). Check cameras and USB bandwidth.')
                self.cv.wait(min(.1,remain))
        raise StopIteration
    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set()
        with self.cv:self.cv.notify_all()
        for t in self.threads:t.join(timeout=2.)
        if any(t.is_alive() for t in self.threads):print('WARNING: camera driver read did not return; close program before reopening camera.',flush=True)
    def __exit__(self,*args):self.close()


def load_live_calibration(path,top_index,side_index):
    """No guessed D2 calibration; require explicitly measured live config."""
    import yaml
    import numpy as np
    c=yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(c,dict) or c.get('status')!='measured_live':raise ValueError('Use a measured_live camera calibration, not provisional D2 values.')
    def num(v):
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Missing/non-finite calibration number')
        return v
    def bounds(box,wh):
        if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise ValueError('ROI must contain four integers')
        x,y,x2,y2=box;w,h=wh
        if not 0<=x<x2<=w or not 0<=y<y2<=h:raise ValueError('ROI outside calibrated image')
    for name,idx in [('top',top_index),('side',side_index)]:
        v=c[name];wh=v['resolution_wh']
        if type(v['camera_index'])!=int or v['camera_index']!=idx:raise ValueError(f'{name} camera index differs from calibration')
        if v['rotation_deg'] not in (0,90,180,270):raise ValueError('Invalid rotation')
        if len(wh)!=2 or any(type(x)!=int or x<=0 for x in wh):raise ValueError('Invalid resolution')
        bounds(v['motion_roi'] if name=='top' else v['roi'],wh)
    top,side=c['top'],c['side'];matrix=np.asarray(top['camera_matrix'],dtype=float);dist=np.asarray(top['dist_coeffs'],dtype=float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or matrix[0,0]<=0 or matrix[1,1]<=0 or not np.allclose(matrix[2],[0,0,1]):raise ValueError('Invalid camera matrix')
    if dist.ndim!=1 or dist.size not in (4,5,8,12,14) or not np.isfinite(dist).all():raise ValueError('Invalid distortion coefficients')
    if not 0<=num(side['base_y'])<side['resolution_wh'][1]:raise ValueError('Invalid base_y')
    for v in [side['px_per_mm'],side['block_height_mm'],side['tolerance_mm'],c['max_reprojection_error_px']]:
        if num(v)<=0:raise ValueError('Calibration scale/tolerance must be positive')
    num(c['plate_surface_z_mm']);return c



class LiveWindow(StableWindow):
    """Unlike recorded mode, latest camera frames may skip source indices."""
    def feed(self, pair, safe, new_request=False):
        t, i = pair.time_s, pair.top.index
        if not safe:
            return "hand_or_motion"
        if i <= self.last_index or t < self.last_t or t - self.last_t > self.gap or (new_request and self.samples):
            return "gap_or_new_request"
        if t - self.start > self.duration + 1e-9:
            return "window_end"
        self.last_index, self.last_t = i, t
        if not self.samples or t - self.samples[-1].time_s >= self.spacing - 1e-9:
            self.samples.append(pair)
        return "sample_limit" if len(self.samples) == self.count else None


def live_commit_clear(source, reference, top_roi, side_roi, diff_thresh=25, motion_ratio=.006):
    """Check a fresh pair against the exact candidate before advancing a step."""
    from assembleguide.hand.gate import Motion
    # Allow a new pair to arrive, but do not consume frames from the iterator.
    deadline = time.monotonic() + .35
    with source.cv:
        while not source.stop.is_set():
            if source.error:
                return False
            now = time.monotonic() - source.origin
            selected = choose_pair([f for f in source.buffers[0] if f.time_s > reference.top.time_s],
                                   [f for f in source.buffers[1] if f.time_s > reference.side.time_s],
                                   now, source.skew, source.age)
            if selected is not None:
                break
            remain = deadline - time.monotonic()
            if remain <= 0:
                return False
            source.cv.wait(min(.05, remain))
        else:
            return False
    for old, new, roi in ((reference.top, selected[0], top_roi), (reference.side, selected[1], side_roi)):
        m = Motion(roi, old.image.shape[1::-1], diff_thresh)
        m.update(old.image)
        ratio = m.update(new.image)
        if ratio is None or ratio >= motion_ratio:
            return False
    return True


def confirm_live_empty(pair):
    from assembleguide.common.imageio import tile
    name = "AssembleGuide | Empty board confirmation"
    tiles = np.hstack([tile(pair.top.image, "TOP - empty board"), tile(pair.side.image, "SIDE - empty board")])
    view = np.vstack([tiles, np.full((64, tiles.shape[1], 3), (30,30,30), np.uint8)])
    cv2.putText(view, "Empty board? Keep still. ENTER = confirm / ESC = cancel", (12, tiles.shape[0]+37), cv2.FONT_HERSHEY_SIMPLEX, .65, (230,230,230), 1, cv2.LINE_AA)
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, view)
        while True:
            k = cv2.waitKey(50) & 255
            if k in (10,13):
                return True
            if k in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                return False
    finally:
        cv2.destroyWindow(name)


def initialize_live_side_layer(frame, layer_cfg, layer_settings, side, reference_path):
    """Use A's estimator with measured live geometry, never D2 defaults.

    Optional side.reference_edge_y and side.base_x describe a measured empty frame.
    Without reference_edge_y, store the first confirmed empty edge as a baseline
    (vertical correction is zero on that first run; measured base_y is still required).
    Subsequent runs use that baseline for automatic vertical offsets.
    """
    if layer_settings.get('source', 'side') == 'top':
        return layer_cfg, {'status':'skipped_top'}
    started = time.perf_counter()
    w,h = map(int,side['resolution_wh'])
    x1,y1,x2,y2 = map(int,side['roi'])
    bx = float(side.get('base_x', (x1+x2)/2))
    if not math.isfinite(bx) or not x1 <= bx < x2:
        raise ValueError('SIDE base_x must be within the measured ROI')
    cc = CalibrationConfig(reference_base_x=bx, reference_base_y=float(side['base_y']),
        reference_edge_y=0., px_per_mm=float(side['px_per_mm']), frame_width=w, frame_height=h,
        min_plate_width=max(60,round(300*w/1920)), min_plate_area=max(1000,round(10000*w*h/(1920*1080))),
        min_edge_points=max(30,round(100*w/1920)), max_fit_rmse_px=max(1.5,3*h/1080),
        roi_pad_x=max(10,round(30*w/1920)), roi_pad_top=max(40,round(180*h/1080)), roi_pad_bottom=max(10,round(30*h/1080)))
    plate, reason = detect_plate(frame, cc)
    if plate is None:
        raise RuntimeError(f'SIDE automatic calibration failed: {reason}. Check empty green plate and camera setup.')
    px,py,pw,ph = plate.bbox
    if not px <= bx < px+pw or not (x1 <= px+pw/2 < x2 and y1 <= py+ph/2 < y2):
        raise RuntimeError('Detected green plate does not match measured SIDE ROI/base_x.')
    path = Path(reference_path)
    edge = side.get('reference_edge_y')
    origin = 'measured_yaml'
    if edge is None and path.is_file():
        edge = json.loads(path.read_text(encoding='utf-8'))['reference_edge_y']
        origin = 'saved_empty_reference'
    if edge is None:
        edge = plate.edge_y
        origin = 'first_empty_reference'
    edge = float(edge)
    if not math.isfinite(edge) or not 0 <= edge < h:
        raise ValueError('Invalid SIDE reference_edge_y')
    result = calibrate_layer(frame, base_config=layer_cfg, calibration_config=replace(cc, reference_edge_y=edge))
    if not result.ok or not 0 <= result.config.base_y < h:
        raise RuntimeError(f'SIDE automatic calibration failed: {result.reason} (invalid measured geometry or shifted camera)')
    if origin == 'first_empty_reference':
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'reference_edge_y':edge,'base_x':bx,'base_y':side['base_y']},indent=2),encoding='utf-8')
    return result.config, dict(status='ok', elapsed_ms=(time.perf_counter()-started)*1000,
        offset_y=result.offset_y, plate=asdict(result.plate), config=asdict(result.config),
        reference_origin=origin, reference_edge_y=edge, reference_file=str(path),
        note='First empty reference assumes measured base_y is valid at current camera position' if origin=='first_empty_reference' else 'Measured scale retained')


def live_self_test():
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace as N
    im = np.zeros((20,30,3),np.uint8)
    class Fake:
        def __init__(self,index): pass
        def isOpened(self): return True
        def set(self,*args): return True
        def read(self): time.sleep(.015); return True,im.copy()
        def release(self): pass
    with LatestCameraSource(0,1,capture_factory=Fake,timeout_s=1) as src:
        it=iter(src); p=next(it); time.sleep(.12); q=next(it)
        assert q.top.index>p.top.index and q.side.index>p.side.index and abs(q.skew_ms)<=40
        assert src.stats.top_unpaired>0
        assert live_commit_clear(src,q,(0,0,30,20),(0,0,30,20))
    assert not any(t.is_alive() for t in src.threads)
    class Bad(Fake):
        def read(self): return False,None
    try:
        with LatestCameraSource(0,1,capture_factory=Bad,timeout_s=.2) as src: next(iter(src))
    except RuntimeError: pass
    else: raise AssertionError('disconnect was not reported')
    win=LiveWindow(.1,0,count=5,spacing=.06,duration=1.2,gap=.35)
    for i in range(5):
        result=win.feed(N(top=N(index=i*4),time_s=.1+i*.15),True)
    assert result=='sample_limit'
    win=LiveWindow(.1,0,gap=.35);win.feed(N(top=N(index=0),time_s=.1),True)
    assert win.feed(N(top=N(index=5),time_s=.6),True)=='gap_or_new_request'
    frame=np.zeros((720,1280,3),np.uint8);frame[300:360,300:950]=(0,180,0)
    side=dict(resolution_wh=[1280,720],roi=[250,150,1000,400],base_y=300.,px_per_mm=2.5)
    base=LayerConfig(base_y=300.,px_per_mm=2.5,min_height_mm=6.)
    with TemporaryDirectory() as d:
        ref=Path(d)/'ref.json'
        cfg,report=initialize_live_side_layer(frame,base,{'source':'side'},side,ref)
        assert report['reference_origin']=='first_empty_reference' and abs(cfg.base_y-300)<.01 and ref.is_file()
        frame2=np.zeros_like(frame);frame2[305:365,300:950]=(0,180,0)
        cfg,report=initialize_live_side_layer(frame2,base,{'source':'both'},side,ref)
        assert report['reference_origin']=='saved_empty_reference' and abs(cfg.base_y-305)<.01
        assert initialize_live_side_layer(frame,base,{'source':'top'},side,ref)[1]['status']=='skipped_top'
        bad=Path(d)/'bad.yaml';bad.write_text('status: provisional_d2_estimate')
        try: load_live_calibration(bad,0,1)
        except ValueError: pass
        else: raise AssertionError('D2 calibration accepted')
    print('LIVE SELF TEST OK: latest pairs, skipped indices, disconnect, fresh check, measured live calibration and saved reference')


def launch_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from assembleguide.common.imageio import tile
    root=tk.Tk(); root.title('AssembleGuide | LIVE · Auto Calibration + Hand v4')
    root.geometry('870x610'); root.minsize(770,560)
    fields=ttk.Frame(root,padding=20); fields.pack(fill='both',expand=True); fields.columnconfigure(1,weight=1)
    ti=tk.StringVar(value='0'); si=tk.StringVar(value='1'); tr=tk.StringVar(value='0'); sr=tk.StringVar(value='0')
    design=tk.StringVar(value='D01'); layer=tk.StringVar(value='side'); hand=tk.StringVar(value='v4')
    cal=tk.StringVar(value=str(DEFAULT_CALIBRATION)); d1=tk.StringVar(value=str(find_d1_dir())); result=[]
    status=tk.StringVar(value='실측 보정 파일을 선택하세요. 카메라 확인은 보정 없이 가능합니다.')
    def label(txt,r): ttk.Label(fields,text=txt).grid(row=r,column=0,sticky='w',pady=6,padx=(0,10))
    def note(txt,r): ttk.Label(fields,text=txt,wraplength=760).grid(row=r,column=0,columnspan=3,sticky='w',pady=4)
    ttk.Label(fields,text='AssembleGuide',font=('Segoe UI',22,'bold')).grid(row=0,column=0,columnspan=3,sticky='w')
    note('실시간 TOP · SIDE 웹캠 | 자동 캘리브레이션 + Hand v4',1)
    def load_fields():
        try:
            c=load_calibration(Path(cal.get()));
            if c.get('status')!='measured_live': raise ValueError('measured_live 파일이 아닙니다.')
            for name,i,r in [('top',ti,tr),('side',si,sr)]:
                i.set(str(c[name]['camera_index']));r.set(str(c[name]['rotation_deg']))
            load_live_calibration(Path(cal.get()),int(ti.get()),int(si.get()))
            status.set('실측 보정값 확인 완료. 카메라 번호와 회전을 확인하세요.')
        except Exception as exc: status.set('보정 파일 확인 필요: '+str(exc))
    for row,name,index,rot in [(2,'TOP 카메라 번호',ti,tr),(3,'SIDE 카메라 번호',si,sr)]:
        label(name,row);ttk.Combobox(fields,textvariable=index,values=tuple(map(str,range(8))),width=12).grid(row=row,column=1,sticky='w')
        ttk.Combobox(fields,textvariable=rot,values=('0','90','180','270'),state='readonly',width=8).grid(row=row,column=2,sticky='e')
    note('우측: 시계 방향 회전 각도. 실측 보정 파일과 동일해야 합니다.',4)
    def browse(var,folder=False):
        if folder: val=filedialog.askdirectory(parent=root,title='meta.csv가 들어 있는 D1 폴더')
        else: val=filedialog.askopenfilename(parent=root,title='실측 live.yaml 선택',filetypes=[('YAML','*.yaml *.yml'),('All files','*.*')])
        if val:
            var.set(val)
            if not folder: load_fields()
    for row,name,var,folder in [(5,'실측 보정 YAML',cal,False),(6,'D1 데이터 폴더',d1,True)]:
        label(name,row);ttk.Entry(fields,textvariable=var).grid(row=row,column=1,sticky='ew')
        ttk.Button(fields,text='찾기',command=lambda v=var,f=folder:browse(v,f)).grid(row=row,column=2,padx=(8,0))
    for row,name,var,choices in [(7,'설계도',design,('D01','D02')),(8,'층 판정',layer,('side','top','both')),(9,'손 판정',hand,('v4','legacy'))]:
        label(name,row);ttk.Combobox(fields,textvariable=var,values=choices,state='readonly',width=12).grid(row=row,column=1,sticky='w')
    note('SIDE/BOTH: 자동 보정 항상 실행. TOP: 측면 높이 보정 생략(웹캠 2대 연결은 유지).',10)
    ttk.Label(fields,textvariable=status,wraplength=760).grid(row=11,column=0,columnspan=3,sticky='w',pady=5)
    def camera_check():
        name='AssembleGuide | Camera check - Q to close'
        try:
            i,j=int(ti.get()),int(si.get());r,s=int(tr.get()),int(sr.get())
            options=dict(top_rotation=r,side_rotation=s,max_skew_ms=80)
            try:
                c=load_live_calibration(Path(cal.get()),i,j)
                if (r,s)==(c['top']['rotation_deg'],c['side']['rotation_deg']):
                    options.update(top_wh=c['top']['resolution_wh'],side_wh=c['side']['resolution_wh'])
            except Exception: pass
            with LatestCameraSource(i,j,**options) as src:
                cv2.namedWindow(name,cv2.WINDOW_NORMAL)
                for pair in src:
                    a=pair.top.image;b=pair.side.image
                    cv2.imshow(name,np.hstack([tile(a,f'TOP {a.shape[1]}x{a.shape[0]}'),tile(b,f'SIDE {b.shape[1]}x{b.shape[0]}')]))
                    if cv2.waitKey(1)&255 in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:break
        except Exception as exc: messagebox.showerror('카메라 확인 실패',str(exc),parent=root)
        finally:
            try:cv2.destroyWindow(name)
            except cv2.error:pass
    def begin():
        try:
            i,j=int(ti.get()),int(si.get())
            if i==j or min(i,j)<0: raise ValueError('서로 다른 카메라 번호를 선택하세요.')
            cp=Path(cal.get()).expanduser().resolve()
            c=load_live_calibration(cp,i,j)
            if (int(tr.get()),int(sr.get()))!=(c['top']['rotation_deg'],c['side']['rotation_deg']): raise ValueError('카메라 회전 각도가 실측 YAML과 다릅니다.')
            dp=Path(d1.get()).expanduser().resolve();meta=read_d1_meta(dp)
            if not any_d1_image_exists(dp,meta): raise ValueError('D1 meta.csv와 실제 이미지 경로가 일치하지 않습니다.')
            result.extend(['--top-index',str(i),'--side-index',str(j),'--design',design.get(),'--layer-source',layer.get(),'--hand-version',hand.get(),'--calibration',str(cp),'--data-dir',str(dp),'--preview','--parallel-hands'])
            root.destroy()
        except Exception as exc: messagebox.showerror('시작할 수 없습니다',str(exc),parent=root)
    ttk.Button(fields,text='카메라 영상 확인',command=camera_check).grid(row=12,column=0,sticky='ew',pady=10,padx=(0,8))
    ttk.Button(fields,text='실시간 조립 시작',command=begin).grid(row=12,column=1,columnspan=2,sticky='ew',pady=10)
    if DEFAULT_CALIBRATION.is_file():load_fields()
    root.mainloop();return result

def main():
    dpi_aware()
    if len(sys.argv) == 1:
        args = launch_gui()
        if not args:
            return
        sys.argv.extend(args)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--hand-version", choices=["v4", "legacy"], default="v4")
    p.add_argument("--v4-self-test", action="store_true")
    p.add_argument("--live-self-test", action="store_true")
    p.add_argument("--layer-source", choices=["side", "top", "both"], default=None)
    p.add_argument("--calibration-self-test", action="store_true", help="Synthetic automatic calibration test")
    p.add_argument(
        "--ui-self-test",
        action="store_true",
        help="Test only the display composition without AI dependencies",
    )
    p.add_argument(
        "--preview-stride",
        type=int,
        default=5,
        help="Render preview every N pairs; always render event snapshots",
    )
    p.add_argument(
        "--hand-max-side",
        type=int,
        default=0,
        help="Experimental hand detector resize only; 0 preserves original",
    )
    p.add_argument(
        "--parallel-hands",
        action="store_true",
        help="Experimental: TOP and SIDE on separate threads, no skipped frames",
    )
    p.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "NEW"))
    p.add_argument("--top-index", type=int, default=0)
    p.add_argument("--side-index", type=int, default=1)
    p.add_argument("--design", choices=["D01","D02"], default="D01")
    p.add_argument("--max-skew-ms", type=float, default=40.0)
    p.add_argument("--plate-surface-z-mm", type=float, default=None)
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    p.add_argument(
        "--data-dir", type=Path, default=find_d1_dir(), help="새 블록 등록 사진 (D1 크롭)"
    )
    p.add_argument(
        "--model", type=Path, default=Path.home() / ".cache/assembleguide/hand_landmarker.task"
    )
    p.add_argument(
        "--output", type=Path, default=None, help="결과 폴더 (기본 runs/live_auto_cal_v4/)"
    )
    p.add_argument("--preview", action="store_true", help="Live preview is always enabled")
    # 교수 멘토링(11/2): AR 은 2D 오버레이로 충분 → 기본 2d. 3d 는 높이 반영 윤곽(임시 보정값 사용)
    p.add_argument("--ar-mode", choices=["2d", "3d"], default="2d")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--api", default=os.getenv("ASSEMBLEGUIDE_API", "http://127.0.0.1:8001"))
    a = p.parse_args()
    if a.live_self_test:
        live_self_test()
        return
    if a.v4_self_test:
        v4_self_test()
        return
    if a.calibration_self_test:
        calibration_self_test()
        return
    if a.compare:
        compare_runs(*a.compare)
        return
    if a.ui_self_test:
        ui_self_test()
        return
    if a.self_test:
        self_test()
        from dataclasses import dataclass

        import numpy as np

        @dataclass
        class Dummy:
            image: object
            index: int
            time_s: float

        f = Dummy(np.zeros((192, 108, 3), np.uint8), 3, 0.1)
        assert hand_frame(f, 0) is f
        g = hand_frame(f, 96)
        assert g.image.shape == (96, 54, 3) and g.index == 3 and g.time_s == 0.1
        assert (
            should_render(True, False, 1, 5)
            and should_render(False, True, 5, 5)
            and not should_render(False, True, 4, 5)
        )
        t = StageTimes()
        assert list(t.iterate([1, 2])) == [1, 2] and t.calls["video_decode_pair"] == 3
        assert t.call("test", sum, [1, 2]) == 3 and t.calls["test"] == 1
        print("PERFORMANCE SELF TEST OK: 5 additional checks")
        parallel_self_test()
        ui_self_test()
        return
    if a.preview_stride < 1 or a.hand_max_side < 0:
        p.error("Invalid preview stride or hand max side")
    perf = StageTimes()
    if min(a.top_index,a.side_index)<0 or a.top_index==a.side_index:
        p.error("Choose two distinct nonnegative camera indices")
    if not a.model.is_file():
        p.error(f"Model missing: {a.model}")
    try:
        live_cal = load_live_calibration(a.calibration, a.top_index, a.side_index)
    except Exception as exc:
        p.error(f"Measured live calibration required: {exc}")
    a.side_offset = 0.0
    session = f"{a.design}_cam{a.top_index}_{a.side_index}"
    a.preview = True  # exact empty board confirmation / live guidance always visible
    import cv2
    import numpy as np
    import yaml

    from assembleguide.board.pose import RectifyGrid, estimate_pose, rectify
    from assembleguide.board.pose3d import CameraIntrinsics
    from assembleguide.change.block import observe_new_block
    from assembleguide.change.correction import correct_block_geometry
    from assembleguide.common.api_client import request
    from assembleguide.common.design import STUD_MM, footprint, load_blocks, load_design, resolve
    from assembleguide.common.imageio import read_image, save_frame
    from assembleguide import geometry
    from assembleguide.geometry import GeometryObservation, render_guidance
    from types import FunctionType

    # Bind a private copy of observe_geometry to the embedded estimator.
    # No edits to the original module on disk or its globals.
    original_observe = geometry.observe_geometry
    observe_geometry = FunctionType(
        original_observe.__code__,
        dict(original_observe.__globals__, estimate_layer=estimate_layer),
        original_observe.__name__,
        original_observe.__defaults__,
        original_observe.__closure__,
    )
    observe_geometry.__kwdefaults__ = original_observe.__kwdefaults__
    from assembleguide.hand.gate import HandDetector, HandGate, Motion
    from assembleguide.recog.recognizer import Recognizer
    from assembleguide.verify.core import (
        ExpectedStep,
        Observation,
        Verdict,
        verify_frame,
        verify_majority,
    )
    from assembleguide.verify.placement import can_advance, orientation, snap

    if a.output is None:
        from datetime import datetime

        a.output = ROOT / "runs/live_auto_cal_v4" / f"live_{session}_{datetime.now():%y%m%d_%H%M%S}"
    out = a.output.resolve()
    data = a.data_dir.resolve()
    if not (data / "meta.csv").is_file():
        p.error(f"D1 meta.csv not found: {data}. Select the existing D1 folder or use --data-dir.")
    meta = read_d1_meta(data)
    if not any_d1_image_exists(data, meta):
        p.error(f"D1 metadata has no matching images: {data}")
    print(f"D1 DATA: {data}", flush=True)
    calpath = a.calibration.resolve()
    cfgpath = a.config.resolve()
    a.model = a.model.resolve()
    if out.exists():
        raise FileExistsError(f"Output exists: {out}; choose --output NEW_PATH")
    os.chdir(ROOT)
    cal = live_cal
    top, side = cal["top"], cal["side"]
    z = a.plate_surface_z_mm if a.plate_surface_z_mm is not None else cal["plate_surface_z_mm"]
    if z is None or not math.isfinite(z):
        p.error("Measured plate_surface_z_mm needed")
    camera = CameraIntrinsics(
        matrix=np.asarray(top["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(top["dist_coeffs"], dtype=np.float64),
    )
    cfg = yaml.safe_load(cfgpath.read_text(encoding="utf-8-sig"))
    # Measured-live window settings match feat/live-camera; v4 activity thresholds remain unchanged.
    cfg["realtime"]["hand_gate"]["max_gap_s"] = .35
    cfg["realtime"]["hand_gate"]["quiet_s"] = .60
    cfg["realtime"]["window"].update(duration_s=1.2, gap_s=.35)
    jcfg, rt, lcfg = cfg["judge"], cfg["realtime"], cfg["layer"]
    lcfg = dict(lcfg)
    if a.layer_source is not None:
        lcfg["source"] = a.layer_source
    lcfg["auto_calibrate"] = True  # Always enable, regardless of the external YAML.
    layer_cfg = LayerConfig.from_config(side, lcfg)
    auto_calibration = {"status": "not_started"}
    roi = tuple(map(int, side["roi"]))
    wside, hside = side["resolution_wh"]
    if not (0 <= roi[0] < roi[2] <= wside and 0 <= roi[1] < roi[3] <= hside):
        raise ValueError("Invalid side ROI")
    board = cfg["board"]
    grid = RectifyGrid.from_config(board, board_path=board["config"])
    rcfg = cfg["recog"]
    design_id = a.design
    design = load_design(ROOT / f"designs/{design_id}.json")
    blocks = load_blocks(ROOT / "configs/blocks.yaml")
    w, h = design["plate"]
    model = Recognizer.from_config(str(cfgpath), device="cpu")
    registered = register_blocks(model, blocks, data, int(rcfg["shots"]), read_image)
    print(
        f"REGISTER OK | {rcfg['backbone']} head={rcfg['use_head']} "
        f"color={rcfg['use_color']} area={rcfg['use_area']} | {registered}",
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    unknown = Observation(None, None, None, None, None, None, None)
    min_conf = float(rt["min_confidence"])
    min_votes = int(rt["min_agreeing_frames"])
    min_frac = float(rt["min_agreement"])
    window_kw = dict(
        count=int(jcfg["judge_frames"]),
        spacing=float(rt["window"]["spacing_s"]),
        duration=float(rt["window"]["duration_s"]),
        gap=float(rt["window"]["gap_s"]),
    )

    def observe(ref, cur):
        def rect(im):
            pose = estimate_pose(
                im,
                min_markers=board["min_markers"],
                pad_px=board["pad_px"],
                board_path=board["config"],
            )
            return rectify(im, pose, grid) if pose.ok and not pose.stale else None

        with perf.measure("change_guard"):
            guard = change_guard(
                rect(ref.top.image),
                rect(cur.top.image),
                lambda r, c: observe_new_block(r, c, grid, cfg["change"]),
            )
        if guard != "clear":
            return unknown, dict(
                guard=guard,
                geometry_reason=guard,
                geometry_ok=False,
                height_mm=None,
                observed_block=None,
                similarity_score=None,
                x=None,
                y=None,
                layer=None,
                orientation=None,
            )
        o = perf.call(
            "geometry",
            observe_geometry,
            ref.top.image,
            cur.top.image,
            ref.side.image,
            cur.side.image,
            layer_cfg=layer_cfg,
            camera=camera,
            grid=grid,
            side_roi=roi,
            plate_surface_z_mm=z,
            max_reprojection_error_px=float(cal["max_reprojection_error_px"]),
            resolve_layer=None if lcfg["source"] == "side" else resolve_layer,
        )
        height = getattr(o.layer_result, "height_mm", None)
        result = dict(
            guard=guard,
            geometry_reason=o.reason,
            geometry_ok=bool(o.ok),
            height_mm=height,
            layer_reason=o.layer_reason or "side",
            area_mm2=None,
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
        area = recog_area(o)
        pred = perf.call(
            "fewshot", model.predict, cv2.cvtColor(o.block.crop, cv2.COLOR_RGB2BGR), area
        )
        bid = pred.block_id if pred.block_id in blocks else None
        score = float(pred.score)
        if not math.isfinite(score) or not 0 <= score <= 1 or bid is None:
            score = None
        x = y = rot = layer = None
        if o.ok and o.center_mm is not None and bid is not None:
            layer = o.layer
            rot, fr = orientation(
                getattr(o, "corrected_angle_deg", None), blocks[bid], float(jcfg["rot_tol_deg"])
            )
            if fr is not None:
                sx, sy = footprint(blocks[bid], fr)
                x, y = snap(*o.center_mm, sx, sy, STUD_MM, float(rt["snap_tol"]))
                if x is not None and not (0 <= x and 0 <= y and x + sx <= w and y + sy <= h):
                    x = y = None
        result.update(
            area_mm2=area,
            observed_block=bid,
            similarity_score=score,
            x=x,
            y=y,
            layer=layer,
            orientation=rot,
        )
        return Observation(True, x, y, layer, bid, score, rot), result

    def resolve_layer(block, side_result):
        """설정 layer.source 에 따라 상단 겹침 규칙과 측면 결과를 합침."""
        side_layer = side_result.layer if side_result is not None else None
        active = plan or default_plan
        footprints = [
            (q.x * STUD_MM, q.y * STUD_MM, (q.x + q.sx) * STUD_MM, (q.y + q.sy) * STUD_MM)
            for q in active[:accepted]
            if q.layer == 1
        ]
        frac = overlap_fraction(block.region.mask, footprints, grid.px_per_mm, grid.margin_mm)
        top_layer = layer_from_overlap(frac, float(lcfg["top_overlap_min"]))
        return combine_layers(lcfg["source"], side_layer, top_layer)

    def recog_area(o):
        """인식에 넘길 면적. 등록 면적(D1)은 '1층 블록을 판 평면으로 편 면적'이라 같은 기준으로 맞춤.

        2층은 카메라에 가까워 크게 보이므로 원근 보정 비율(1층 가정 / 2층 가정)로 1층 기준 환산.
        층을 모르면 1층으로 보고 그대로 넘긴다.
        """
        planar = o.area_mm2
        if planar is None or o.layer in (None, 1) or not o.ok or o.corrected_area_mm2 is None:
            return planar
        try:
            as_l1 = correct_block_geometry(
                o.block, grid, 1, o.pose, o.pose3d, camera, layer_cfg.block_height_mm, z
            ).area_mm2
        except ValueError:
            return None
        return planar * o.corrected_area_mm2 / as_l1 if as_l1 else None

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
            and o.confidence >= min_conf
            and o.stud_x is not None
            and o.stud_y is not None
            and (square or o.orientation == s.get("rot", 0) % 180)
        )
        if not votes:
            return None
        (x, y), n = votes.most_common(1)[0]
        if n < min_votes or n / len(obs) < min_frac:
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
        "guard",
        "geometry_reason",
        "geometry_ok",
        "height_mm",
        "layer_reason",
        "area_mm2",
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
        "details",
        "window_stop",
        "guard_review",
        "action",
        "assembly_verdict",
    ]
    accepted = 0
    plan = None
    default_plan = resolve(design, blocks)
    halted = False
    review_reason = ""
    results = []
    ref = None
    initial_pair = None
    pending = None
    rid = 0
    n = 0
    last = "START"
    stop = "user_interrupt"
    source = None
    last_pair = None
    hg = rt["hand_gate"]
    gate = HandGate(float(hg["quiet_s"]), int(hg["quiet_frames"]), float(hg["max_gap_s"]))
    motion_diff = int(rt["motion_diff"])
    top_roi = tuple(top["motion_roi"])
    def new_gate():
        if a.hand_version == "v4":
            # Use the measured LIVE ROI, not scaled D2 pixel coordinates.
            return V4HandGate(top_roi, float(hg["max_gap_s"]))
        return HandGate(float(hg["quiet_s"]), int(hg["quiet_frames"]), float(hg["max_gap_s"]))
    gate = new_gate()
    mt = Motion(top_roi, tuple(top["resolution_wh"]), motion_diff)
    ms = Motion(roi, tuple(side["resolution_wh"]), motion_diff)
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
        nonlocal accepted, plan, ref, halted, last, review_reason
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
        per = perf.call(
            "verify_frame", lambda: [verify_frame(e, o, min_confidence=min_conf) for o in obs]
        )
        all_no_change = bool(obs) and all(o.change_detected is False for o in obs)
        v = (
            perf.call(
                "verify_majority",
                verify_majority,
                e,
                obs,
                min_confidence=min_conf,
                min_agreeing_frames=min_votes,
                min_agreement_fraction=min_frac,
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
            "paused",
        )
        if interrupted:
            v = Verdict("UNKNOWN", total_frames=len(obs), details="Interrupted stable window")
        support = [i for i, d in enumerate(per) if d.status == "CORRECT"]
        guards = sorted({d["guard"] for d in details if d["guard"] != "clear"})
        if guards:
            v = Verdict("UNKNOWN", total_frames=len(obs), details=";".join(guards))
        cascade = (
            rt["cascade_guard"]
            and halted
            and v.status not in ("CORRECT", "NO_CHANGE", "UNKNOWN")
            and later_step_block(obs, proposal or default_plan, accepted)
        )
        if cascade:
            # 앞 단계가 보류인 채 다음 단계 블록이 놓임 → 오류가 아니라 앞 단계 확인 필요
            v = Verdict("UNKNOWN", total_frames=len(obs), details="previous_step_unconfirmed")
        action = retry_action(
            proposal is not None
            and can_advance(
                v.status,
                v.winning_votes,
                len(obs),
                len(support),
                min_frames=min_votes,
                min_votes=min_votes,
                min_fraction=min_frac,
            ),
            v.status == "NO_CHANGE" and all_no_change,
            not guards,
            interrupted,
        )
        if action == "simulated_accept" and not live_commit_clear(source, pairs[support[-1]], top_roi, roi, motion_diff, float(rt["motion_ratio"])):
            v = Verdict("UNKNOWN", total_frames=len(obs), details="live_commit_not_fresh_or_board_moved")
            guards.append("live_commit_not_fresh_or_board_moved")
            action = "hold_and_retry"
        if action == "simulated_accept":
            ref = pairs[support[-1]]
            plan = proposal
            accepted += 1
            halted = False
            review_reason = ""
        elif action == "keep_reference_no_change":
            halted = False
            review_reason = ""
        else:
            halted = True
            review_reason = ";".join(guards) or (
                "previous_step_unconfirmed" if cascade else v.status
            )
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
            details=v.details,
            window_stop=why,
            guard_review=";".join(guards),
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

    controls = PreviewControls()

    def render(pair, state, snapshot=False, final=False):
        active = plan or default_plan
        target = active[accepted] if accepted < len(active) else None
        pose = estimate_pose(pair.top.image)
        tracked = bool(pose.ok and not pose.stale)
        kind = warning_kind(halted, last, tracked, target)
        cam = camera if a.ar_mode == "3d" else None
        height = float(side["block_height_mm"])
        max_err = float(cal["max_reprojection_error_px"])
        poly, pose3d = (
            warning_polygon(pair.top.image, pose, target, cam, height, z, max_err, STUD_MM)
            if kind
            else (None, None)
        )
        obs = GeometryObservation(pose=pose, pose3d=pose3d, reason="pending")
        kwargs = dict(
            status="pending",
            camera=cam,
            block_height_mm=height,
            plate_surface_z_mm=z,
            max_reprojection_error_px=max_err,
        )
        shown_target = target if tracked else None
        alt = None
        image = None
        if kind and poly is not None:
            try:
                image = render_warning_variant(
                    render_guidance,
                    pair.top.image,
                    obs,
                    shown_target,
                    len(active),
                    kwargs,
                    poly,
                    warning_color(kind, 0),
                )
                if image is not None and kind == "wrong":
                    alt = render_warning_variant(
                        render_guidance,
                        pair.top.image,
                        obs,
                        shown_target,
                        len(active),
                        kwargs,
                        poly,
                        warning_color(kind, 0.51),
                    )
                if image is None or (kind == "wrong" and alt is None):
                    image = alt = None
                    if not getattr(controls, "warned_stroke", False):
                        print(
                            "UI: original AR stroke could not be matched; keeping original guide and error card.",
                            flush=True,
                        )
                        controls.warned_stroke = True
            except (TypeError, ValueError, AttributeError, cv2.error) as exc:
                image = alt = None
                if not getattr(controls, "warned_stroke", False):
                    print("UI: original AR stroke recolor unavailable:", exc, flush=True)
                    controls.warned_stroke = True
        if image is None:
            image = render_guidance(pair.top.image, obs, shown_target, len(active), **kwargs)
        end = top_display_height(image, pair.top.image.shape, pose)
        image = image[:end]
        alt = (
            alt[:end]
            if alt is not None and alt.shape[1:] == image.shape[1:] and alt.shape[0] >= end
            else None
        )
        fps = n / max(time.perf_counter() - start, 1e-6)
        view_args = dict(
            accepted=accepted,
            total=len(active),
            target=target,
            anchored=plan is not None,
            state=state,
            verdict=last,
            held=halted,
            review=review_reason,
            tracked=tracked,
            time_s=pair.time_s,
            final=final,
            plan=active,
            fps=fps,
            design_id=design_id,
        )

        def compose(size):
            normal = build_user_view(image, pair.side.image, **view_args, view_size=size)
            dim = None
            if alt is not None:
                # Only replace the TOP video panel; all UI elements are identical.
                import cv2

                dim = normal.copy()
                scale = size[0] / VIEW_W
                x, y, w, h = fit_rect(alt.shape, tuple(round(v * scale) for v in TOP_BOX))
                interpolation = (
                    cv2.INTER_AREA if w <= alt.shape[1] and h <= alt.shape[0] else cv2.INTER_CUBIC
                )
                dim[y : y + h, x : x + w] = cv2.resize(alt, (w, h), interpolation=interpolation)
            return normal, dim

        display, dim = compose(controls.native_size() if a.preview else DEFAULT_VIEW_SIZE)
        if snapshot:
            save_frame(out / f"ar_{pair.top.index:04d}.jpg", draw_controls(display))
        if a.preview:
            controls.update(display, dim, kind, final, builder=compose)
            return controls.poll()
        return False

    try:
        with ExitStack() as stack:
            source = stack.enter_context(
                LatestCameraSource(a.top_index, a.side_index,
                    top_rotation=top["rotation_deg"], side_rotation=side["rotation_deg"],
                    top_wh=top["resolution_wh"], side_wh=side["resolution_wh"], max_skew_ms=a.max_skew_ms)
            )
            hand_conf = float(rt["hand_min_confidence"])
            if a.parallel_hands:
                detect_parallel = stack.enter_context(
                    parallel_hand_detectors(lambda st, m: HandDetector(st, m, hand_conf), a.model)
                )
            else:
                td = HandDetector(stack, a.model, hand_conf)
                sd = HandDetector(stack, a.model, hand_conf)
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
                    "gate_reason", "v4_change_ratio", "v4_internal_state",
                ]
            )
            if a.upload:
                if request(base, "/health").get("status") != "ok":
                    raise RuntimeError("API health check failed")
                sid = request(
                    base,
                    "/sessions",
                    {"design_id": design_id, "participant": "RETRY_" + session, "mode": "ar"},
                )["session_id"]
                save_receipt()
            if a.preview:
                controls.open()
            print("LIVE READY | keep the board empty and still until confirmation", flush=True)
            last_pause_epoch = controls.pause_epoch
            for pair in perf.iterate(source):
                n += 1
                last_pair = pair
                if pair.top.image.shape[1::-1] != tuple(
                    top["resolution_wh"]
                ) or pair.side.image.shape[1::-1] != tuple(side["resolution_wh"]):
                    raise ValueError("Calibration resolution mismatch")
                if a.parallel_hands:
                    # Measure joint wall time once; avoid double-counting overlap.
                    with perf.measure("hand_pair_parallel"):
                        (th, _), (sh, _) = detect_parallel(
                            hand_frame(pair.top, a.hand_max_side),
                            hand_frame(pair.side, a.hand_max_side),
                        )
                else:
                    with perf.measure("hand_top"):
                        th, _ = td.detect(hand_frame(pair.top, a.hand_max_side))
                    with perf.measure("hand_side"):
                        sh, _ = sd.detect(hand_frame(pair.side, a.hand_max_side))
                with perf.measure("motion"):
                    tm, sm = mt.update(pair.top.image), ms.update(pair.side.image)
                hand = bool(th or sh)
                motion = tm is None or sm is None or max(tm, sm) >= float(rt["motion_ratio"])
                if controls.pause_epoch != last_pause_epoch:
                    last_pause_epoch = controls.pause_epoch
                    if pending is not None and ref is not None:
                        finish(pending,"paused",pair,fw,vw,ff,vf); pending=None
                    gate = new_gate()
                    if a.hand_version == "v4" and ref is not None:
                        gate.baseline = gate.color_mask(ref.top.image)
                    print("LIVE: paused/resumed; pending window cleared. Keep board unchanged during pause.",flush=True)
                if a.hand_version == "v4":
                    top_moving = tm is not None and tm >= 0.006
                    r = gate.update(pair.time_s, bool(th), top_moving, pair.top.image,
                                    safe=not (hand or motion))
                else:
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
                        r.reason,
                        getattr(gate, "change_ratio", ""),
                        getattr(gate, "state", ""),
                    ]
                )
                if ref is None:
                    pose = estimate_pose(pair.top.image)
                    if hand or motion or not pose.ok or pose.stale:
                        if render(pair, "HAND_IN" if hand else "IDLE"):
                            stop="user_interrupt"; break
                        continue
                    if not confirm_live_empty(pair):
                        stop="user_interrupt";break
                    if not live_commit_clear(source,pair,top_roi,roi,motion_diff,float(rt["motion_ratio"])):
                        print("Board moved or no fresh frames. Confirm again.",flush=True);continue
                    import hashlib
                    reference_path = ROOT / "runs/live_calibration_refs" / (hashlib.sha256(calpath.read_bytes()).hexdigest()[:24] + ".json")
                    layer_cfg, auto_calibration = perf.call("side_auto_calibration", initialize_live_side_layer,
                        pair.side.image, layer_cfg, lcfg, side, reference_path)
                    print("SIDE CALIBRATION:",json.dumps(auto_calibration),flush=True)
                    if not live_commit_clear(source,pair,top_roi,roi,motion_diff,float(rt["motion_ratio"])):
                        print("Board moved during calibration. Confirm again.",flush=True);continue
                    ref=pair
                    initial_pair=dict(top_index=pair.top.index,side_index=pair.side.index,top_time_s=pair.top.time_s,side_time_s=pair.side.time_s)
                    gate=new_gate()
                    if a.hand_version=="v4":gate.baseline=gate.color_mask(pair.top.image)
                    # Ignore all pre-confirmation gate events.
                    render(pair,"READY",True)
                    if controls.stop:stop="user_interrupt";break
                    continue
                if pending is not None:
                    why = pending.feed(pair, not (hand or motion), r.request)
                    if why is not None:
                        finish(pending, why, pair, fw, vw, ff, vf)
                        pending = None
                        snapshot = True
                if accepted == len(design["steps"]):
                    stop = "complete"
                    break
                if r.request:
                    rid += 1
                    if pending is None:
                        pending = LiveWindow(pair.time_s, pair.top.index, **window_kw)
                        pending.feed(pair, not (hand or motion))
                if n % 100 == 0:
                    print(f"PAIR {n}: {r.state} | simulated accepted {accepted}", flush=True)
                if should_render(snapshot, a.preview, n, a.preview_stride):
                    if perf.call(
                        "ar_render_preview",
                        render,
                        pair,
                        "JUDGING" if pending is not None else r.state,
                        snapshot,
                    ):
                        stop = "user_interrupt"
                        break
                elif a.preview:
                    if controls.poll():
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
        elapsed = time.perf_counter() - start
        summary = dict(
            mode="live_camera_diagnostic_auto_cal_v4",
            camera_indices=[a.top_index,a.side_index],
            live_session=session,
            initial_pair=initial_pair,
            stop_reason=stop,
            error=error,
            processed_pairs=n,
            requests=rid,
            simulated_accepted_steps=accepted,
            total_steps=len(design["steps"]),
            counts=dict(Counter(r["verdict"] for r in results)),
            held_on_unaccepted_change=halted,
            retry_holds=sum(r["action"] == "hold_and_retry" for r in results),
            guard_reviews=sum(bool(r.get("guard_review")) for r in results),
            side_offset_s=a.side_offset,
            plate_surface_z_mm=z,
            calibration_status=cal.get("status"),
            side_auto_calibration=auto_calibration,
            physical_sync_verified=False,
            assembly_verdict="pending",
            elapsed_wall_s=elapsed,
            processed_pairs_per_second=n / elapsed if elapsed else None,
            api_session_id=sid,
            api_events=len(records),
            api_readback_ok=readback,
            pair_stats=asdict(source.stats) if source else None,
            limitations=[
                "first usable board pair visually confirmed empty before judging",
                "measured live geometry; automatic SIDE baseline correction retains measured scale; similarity proxy",
                "host read timestamps are not hardware exposure synchronization; skipped frames may miss short hand events",
                "retry at next hand-gate request; no actual approval or automatic rollback; reverse/residual change guard is conservative and not a full-board proof; completion stops additional checks",
                "API final is a compatibility label; all verdicts pending",
                "live window 1.2s / max gap .35s; v4 is an experimental online port, not the offline evaluation",
                "fresh ROI precommit check is not proof of no intervening hand motion",
            ],
        )
        summary["ui_mode"] = "dual_view_live_hd"
        summary["ar_recolor_unavailable"] = bool(getattr(controls, "warned_stroke", False))
        summary["ui_restart_requested"] = controls.restart
        summary["limitations"].append(
            "UI pause and display overhead are included in wall time; FPS is not a controlled benchmark."
        )
        summary["performance_settings"] = dict(
            preview=a.preview,
            preview_stride=a.preview_stride,
            hand_max_side=a.hand_max_side,
            parallel_hands=a.parallel_hands,
        )
        # 이 실행이 어떤 설정으로 돌았는지 (baseline 비교·재현용)
        summary["design_id"] = design_id
        summary["judge_settings"] = dict(
            live_window=window_kw,
            hand_max_gap_s=hg["max_gap_s"],
            hand_version=a.hand_version,
            hand_v4_roi=top_roi if a.hand_version == "v4" else None,
            hand_v4_online_adaptation=a.hand_version == "v4",
            layer_source=lcfg["source"],
            layer_auto_calibrate=lcfg.get("auto_calibrate", True),
            layer_min_height_mm=lcfg.get("min_height_mm"),
            cascade_guard=bool(rt["cascade_guard"]),
            recog=dict(
                backbone=rcfg["backbone"],
                use_head=rcfg["use_head"],
                use_color=rcfg["use_color"],
                use_area=rcfg["use_area"],
                registered=registered,
            ),
            ar_mode=a.ar_mode,
            config=str(cfgpath),
            calibration=str(calpath),
        )
        if a.parallel_hands:
            summary["limitations"].append(
                "parallel hand mode is experimental; compare decision trace and validate on target hardware"
            )
        timing = perf.report()
        measured = sum(x["seconds"] for x in timing.values())
        (out / "performance.json").write_text(
            json.dumps(
                dict(
                    elapsed_wall_s=elapsed,
                    processed_pairs=n,
                    processed_pairs_per_second=summary["processed_pairs_per_second"],
                    stages=timing,
                    unattributed_seconds=max(0, elapsed - measured),
                    settings=summary["performance_settings"],
                ),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        (out / "realtime_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        print("SAVED:", out)
        if a.preview:
            try:
                if stop == "complete" and error is None and last_pair is not None and ref is not None:
                    print("Diagnostic assembly steps matched. Choose Restart or Close.", flush=True)
                    render(last_pair, "COMPLETE", final=True)
            except Exception as exc:
                print("UI close warning:", exc, flush=True)
            finally:
                cv2.destroyAllWindows()

    if controls.restart and error is None:
        from datetime import datetime

        args = []
        skip = False
        for item in sys.argv[1:]:
            if skip:
                skip = False
                continue
            if item == "--output":
                skip = True
                continue
            if item.startswith("--output="):
                continue
            args.append(item)
        fresh = out.with_name(out.name + "_restart_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        sys.argv = [sys.argv[0], *args, "--output", str(fresh)]
        return True
    return False


def calibration_self_test():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[470:561, 950:1710] = (0, 180, 0)
    base = LayerConfig(base_y=470.0, px_per_mm=3.4, min_height_mm=6.0)
    corrected, report = initialize_side_layer(frame, base, {"source": "side"})
    assert report["status"] == "ok" and corrected.use_color_filter
    assert abs(corrected.base_y - 469.81) < 0.01
    for expected in (1, 2):
        cur = frame.copy()
        y = round(corrected.base_y - expected * 19.2 * corrected.px_per_mm)
        cur[y:470, 1100:1200] = (0, 0, 220)
        result = estimate_layer(frame, cur, corrected, (950, 310, 1710, 580))
        assert result.layer == expected, result
    assert initialize_side_layer(frame, base, {"source": "top"})[1]["status"] == "skipped_top"
    # Even an old YAML with auto_calibrate: false cannot disable calibration.
    for source in ("side", "both"):
        forced, forced_report = initialize_side_layer(frame, base, {"source": source, "auto_calibrate": False})
        assert forced == corrected and forced_report["status"] == "ok"
    assert combine_layers("both", 1, 2) == (None, "layer_conflict")
    try:
        initialize_side_layer(np.zeros_like(frame), base, {"source": "side"})
    except RuntimeError:
        pass
    else:
        raise AssertionError("Calibration failure was not reported")
    print("AUTO CALIBRATION SELF TEST OK: synthetic plate, layer 1/2, TOP skip, SIDE/BOTH always-on, BOTH conflict, failure")


if __name__ == "__main__":
    while main():
        pass
