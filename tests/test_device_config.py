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


def test_queue_source_confirm_is_taken_once():
    from server.stream import QueueSource

    q = QueueSource((40, 80))
    assert q.take_confirm() is False
    q.confirm()
    assert q.take_confirm() is True and q.take_confirm() is False
    q.skip()
    assert q.take_confirm() is False
    assert q.take_skip() is True and q.take_skip() is False


def test_hand_gate_motion_arming():
    from assembleguide.hand.gate import HandGate

    off = HandGate(0.1, 2, 1.0)
    on = HandGate(0.1, 2, 1.0, motion_arm_frames=2)
    states_off, states_on = [], []
    for i, m in enumerate([True, True, False, False, False]):
        states_off.append(off.update(i * 0.1, False, m).state)
        states_on.append(on.update(i * 0.1, False, m).state)
    assert "JUDGE_REQUEST" not in states_off  # 손 없이 움직임만 → 기존엔 무장 안 됨
    assert states_on[1] == "HAND_IN" and "JUDGE_REQUEST" in states_on


def test_reverse_occlusion_rule():
    from types import SimpleNamespace as N

    from assembleguide.app import reverse_is_occlusion

    cfg = dict(ignore_occluded=True, min_area_mm2=200, adjacent_mm=1, covered_frac=0.6)
    rmask = np.zeros((10, 10), bool)
    rmask[2:4, 2:6] = True
    fmask = np.zeros((10, 10), bool)
    fmask[3:8, 2:6] = True
    rev = N(region=N(mask=rmask, area_mm2=500))
    fwd = N(region=N(mask=fmask))
    assert reverse_is_occlusion(rev, fwd, cfg, 1.0)  # 새 블록이 덮음
    far = np.zeros((10, 10), bool)
    far[8:10, 8:10] = True
    assert not reverse_is_occlusion(rev, N(region=N(mask=far)), cfg, 1.0)
    assert not reverse_is_occlusion(rev, None, cfg, 1.0)  # 진짜로 없어짐
    assert reverse_is_occlusion(N(region=N(mask=rmask, area_mm2=53)), None, cfg, 1.0)  # 작은 띠
    assert not reverse_is_occlusion(rev, fwd, dict(cfg, ignore_occluded=False), 1.0)


def test_reverse_occlusion_by_color_coverage():
    from types import SimpleNamespace as N

    from assembleguide.app import reverse_is_occlusion

    cfg = dict(ignore_occluded=True, min_area_mm2=0, adjacent_mm=1, covered_frac=0.6)
    color = dict(plate_hue=[35, 90], sat_min=70, val_min=50)
    rmask = np.zeros((10, 10), bool)
    rmask[2:5, 2:5] = True
    rev = N(region=N(mask=rmask, area_mm2=500))
    green = np.zeros((10, 10, 3), np.uint8)
    green[:] = (40, 160, 40)  # 판 초록 (BGR)
    blue = green.copy()
    blue[2:5, 2:5] = (200, 60, 20)  # 위에 파랑 블록이 덮음
    assert reverse_is_occlusion(rev, None, cfg, 1.0, blue, color)
    assert not reverse_is_occlusion(rev, None, cfg, 1.0, green, color)  # 판이 드러남 = 진짜 빠짐


def test_lookback_fill_only_spaced_quiet_frames():
    from types import SimpleNamespace as N

    from assembleguide.app import lookback_fill

    quiet = [N(time_s=t) for t in (0.0, 0.03, 0.06, 0.10, 0.13)]
    got = lookback_fill(quiet, [N(time_s=0.20)], 3, 0.06)
    assert [p.time_s for p in got] == [0.06, 0.13, 0.20]
    assert lookback_fill(quiet[:1], [N(time_s=0.20)], 3, 0.06) is None
