"""Paired BGR frame input for AssembleGuide; no recognition or assembly decisions.

File timestamps use index / nominal FPS (CFR approximation, matching the D2
candidate extractor). Live timestamps use the host monotonic clock after grab,
not sensor exposure time. Pairing is not proof of physical synchronization.
"""

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    time_s: float
    image: np.ndarray  # original resolution, BGR


@dataclass(frozen=True)
class FramePair:
    top: Frame
    side: Frame | None  # None = 상단만 (트랙 2 폰)
    side_offset_s: float

    @property
    def skew_ms(self) -> float:
        """SIDE timestamp minus TOP timestamp after applying offset (상단만이면 0)."""
        if self.side is None:
            return 0.0
        return (self.side.time_s - self.side_offset_s - self.top.time_s) * 1000

    @property
    def time_s(self) -> float:
        return self.top.time_s


@dataclass
class PairStats:
    top_read: int = 0
    side_read: int = 0
    paired: int = 0
    top_unpaired: int = 0
    rejected_live: int = 0


def _validate(offset, tolerance_ms):
    if not math.isfinite(offset) or not math.isfinite(tolerance_ms) or tolerance_ms <= 0:
        raise ValueError("Offset must be finite and max skew must be positive and finite")


class FileSource:
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Cannot open {self.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(self.fps) or self.fps <= 0:
            self.cap.release()
            raise ValueError(f"Invalid FPS: {self.path}")
        self.index = 0

    def read(self):
        ok, image = self.cap.read()
        if not ok or image is None:
            return None
        frame = Frame(self.index, self.index / self.fps, image)
        self.index += 1
        return frame

    def close(self):
        self.cap.release()


def pair_files(top, side, stats, offset=0.0, tolerance_ms=40.0) -> Iterator[FramePair]:
    """Nearest available SIDE frame; monotonic indices, no frame reuse.

    A positive offset means SIDE local timestamp = TOP local timestamp + offset.
    Only two SIDE frames are buffered. Missing pairs are dropped, not fabricated.
    """
    _validate(offset, tolerance_ms)
    tolerance = tolerance_ms / 1000

    def read_side():
        f = side.read()
        if f is not None:
            stats.side_read += 1
        return f

    previous = None
    upcoming = read_side()
    last_used = -1
    while True:
        t = top.read()
        if t is None:
            break
        stats.top_read += 1
        target = t.time_s + offset
        while upcoming is not None and upcoming.time_s < target:
            previous, upcoming = upcoming, read_side()
        options = [f for f in (previous, upcoming) if f is not None and f.index > last_used]
        best = min(options, key=lambda f: (abs(f.time_s - target), f.index), default=None)
        if best is None or abs(best.time_s - target) > tolerance + 1e-9:
            stats.top_unpaired += 1
            continue
        last_used = best.index
        stats.paired += 1
        yield FramePair(t, best, offset)


class PairedFileSource:
    """One-pass iterable yielding FramePair, usable in a with block."""

    def __init__(self, top_path, side_path, side_offset_s=0.0, max_skew_ms=40.0):
        _validate(side_offset_s, max_skew_ms)
        self.top = FileSource(top_path)
        try:
            self.side = FileSource(side_path)
        except BaseException:
            self.top.close()
            raise
        self.offset = side_offset_s
        self.tolerance = max_skew_ms
        self.stats = PairStats()
        self._started = False

    def __iter__(self):
        if self._started:
            raise RuntimeError("Source is single-pass; reopen to replay")
        self._started = True
        return pair_files(self.top, self.side, self.stats, self.offset, self.tolerance)

    def close(self):
        self.top.close()
        self.side.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TopOnlyFileSource:
    """상단 영상 하나 (트랙 2 폰). PairedFileSource 와 같은 모양, pair.side = None."""

    def __init__(self, top_path):
        self.top = FileSource(top_path)
        self.stats = PairStats()
        self._started = False

    def __iter__(self):
        if self._started:
            raise RuntimeError("Source is single-pass; reopen to replay")
        self._started = True
        return self._frames()

    def _frames(self) -> Iterator[FramePair]:
        while (t := self.top.read()) is not None:
            self.stats.top_read += 1
            self.stats.paired += 1
            yield FramePair(t, None, 0.0)

    def close(self):
        self.top.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class PairedWebcamSource:
    """Initial webcam adapter: grab both before decode, reject large host skew.

    This is a starting point, not hardware sync. Driver buffering can introduce
    unknown exposure delay. Actual dual-camera capture must be validated later.
    """

    def __init__(self, top_index=0, side_index=1, max_skew_ms=40.0):
        _validate(0.0, max_skew_ms)
        if top_index == side_index or min(top_index, side_index) < 0:
            raise ValueError("Specify two distinct non-negative camera indices")
        self.top = cv2.VideoCapture(top_index)
        try:
            self.side = cv2.VideoCapture(side_index)
        except BaseException:
            self.top.release()
            raise
        if not self.top.isOpened() or not self.side.isOpened():
            self.close()
            raise RuntimeError("Could not open both cameras; check camera indices and permissions")
        self.tolerance = max_skew_ms
        self.stats = PairStats()
        self._started = False

    def __iter__(self):
        if self._started:
            raise RuntimeError("Source is single-pass; reopen to restart")
        self._started = True
        origin = time.monotonic()
        index = 0
        while True:
            ok_top = self.top.grab()
            t = time.monotonic() - origin
            ok_side = self.side.grab()
            s = time.monotonic() - origin
            if not ok_top or not ok_side:
                raise RuntimeError("Webcam grab failed")
            ok_top, top = self.top.retrieve()
            ok_side, side = self.side.retrieve()
            if not ok_top or not ok_side or top is None or side is None:
                raise RuntimeError("Webcam frame retrieval failed")
            pair = FramePair(Frame(index, t, top), Frame(index, s, side), 0.0)
            index += 1
            self.stats.top_read += 1
            self.stats.side_read += 1
            if abs(pair.skew_ms) > self.tolerance:
                self.stats.rejected_live += 1
                self.stats.top_unpaired += 1
                continue
            self.stats.paired += 1
            yield pair

    def close(self):
        self.top.release()
        self.side.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
