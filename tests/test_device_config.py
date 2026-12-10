"""장치별 설정(configs/device_*.yaml) 합치기, 상단만 입력, 서버 프레임 줄, 목표 사각형 좌표."""

from types import SimpleNamespace

import numpy as np
import pytest

from assembleguide.app import target_corners_px
from assembleguide.common.config import deep_merge, list_devices, load_config
from assembleguide.common.video_source import Frame, FramePair


def test_deep_merge_keeps_other_keys():
    base = {"recog": {"backbone": "a", "md5": {"a": 1, "b": 2}}, "judge": {"k": 5}}
    out = deep_merge(base, {"recog": {"md5": {"b": 3}}})
    assert out == {"recog": {"backbone": "a", "md5": {"a": 1, "b": 3}}, "judge": {"k": 5}}
    assert base["recog"]["md5"]["b"] == 2  # 원본은 그대로


def test_no_device_is_default():
    cfg = load_config()
    assert cfg["device"] is None and cfg["recog"]["backbone"] == "dinov2_vits14"


def test_devices_exist_and_override():
    assert {"webcam", "phone"} <= set(list_devices())
    web = load_config(device="webcam")
    assert web["recog"]["backbone"] == "resnet18" and "webmix" in web["recog"]["head_path"]
    assert web["layer"]["source"] == "side" and not web["device"].get("top_only")
    assert web["judge"] == load_config()["judge"]  # 판정 숫자는 공통
    phone = load_config(device="phone")
    assert phone["device"]["top_only"] and phone["layer"]["source"] == "top"
    assert phone["recog"]["registry_path"] != web["recog"]["registry_path"]


def test_unknown_device():
    with pytest.raises(FileNotFoundError):
        load_config(device="nope")


def test_top_only_pair_has_zero_skew():
    pair = FramePair(Frame(0, 0.5, np.zeros((2, 2, 3), np.uint8)), None, 0.0)
    assert pair.skew_ms == 0.0 and pair.time_s == 0.5


def test_target_corners_identity_homography():
    # H = 단위 행렬이면 픽셀 = mm. 2x4 블록 (x=1, y=2) → 16 mm 칸
    target = SimpleNamespace(x=1, y=2, sx=4, sy=2)
    c = target_corners_px(np.eye(3), target, 16.0)
    assert c == [[16.0, 32.0], [80.0, 32.0], [80.0, 64.0], [16.0, 64.0]]
    assert target_corners_px(None, target, 16.0) is None


def test_queue_source_drops_oldest_and_resizes():
    from server.stream import QueueSource

    q = QueueSource((40, 80), maxsize=2)
    for i in range(3):
        q.push(np.zeros((80, 40, 3), np.uint8), t=i * 0.1)
    assert q.dropped == 1
    q2 = QueueSource((40, 80))
    q2.push(np.zeros((160, 80, 3), np.uint8), t=0.0)  # 같은 비율 → 줄임
    with pytest.raises(ValueError):
        q2.push(np.zeros((40, 80, 3), np.uint8))  # 비율 다름
