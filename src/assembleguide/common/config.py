"""설정 읽기: configs/default.yaml + 장치별 설정 configs/device_{장치}.yaml 덮어쓰기.

트랙 1(웹캠 작업장)과 트랙 2(폰 현장)는 카메라가 달라 헤드·등록 파일·렌즈 보정·층 판정 방식이 다르다.
판정 숫자(judge·realtime 등)는 default.yaml 하나를 같이 쓰고, 장치마다 다른 값만 device 파일에 둔다.

    cfg = load_config()                    # default.yaml 그대로 (장치 지정 안 함 = 예전 동작)
    cfg = load_config(device="webcam")     # + configs/device_webcam.yaml
    cfg["device"]["calibration"]           # 장치 전용 값 (default.yaml 에는 없음)

device 파일 형식: `device:` 절(이름·보정 파일·새 블록 등록 사진·등록 파일 만들 크롭) +
default.yaml 과 같은 이름의 절(recog·layer 등)은 깊게 덮어쓴다 (적은 키만 바뀜).
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/default.yaml"


def device_path(device: str, root: Path = ROOT) -> Path:
    """장치 이름 → configs/device_{장치}.yaml 경로."""
    return root / "configs" / f"device_{device}.yaml"


def list_devices(root: Path = ROOT) -> list[str]:
    """configs/ 안에 있는 장치 이름 목록."""
    return sorted(p.stem.removeprefix("device_") for p in (root / "configs").glob("device_*.yaml"))


def deep_merge(base: dict, over: dict) -> dict:
    """base 에 over 를 깊게 덮어쓴 새 dict (dict 는 키별로 합치고, 나머지 값은 통째로 바꿈)."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}


def load_config(path: str | Path = DEFAULT_CONFIG, device: str | None = None) -> dict:
    """기본 설정 + (있으면) 장치 설정을 합친 dict. 장치 없으면 cfg['device'] = None."""
    cfg = _read(Path(path))
    if device is None:
        cfg["device"] = None
        return cfg
    dpath = device_path(device, Path(path).resolve().parents[1])
    if not dpath.exists():
        raise FileNotFoundError(f"장치 설정 없음: {dpath} (있는 장치: {list_devices()})")
    over = _read(dpath)
    unknown = set(over) - set(cfg) - {"device"}
    if unknown:
        raise KeyError(f"{dpath.name}: default.yaml 에 없는 절 {sorted(unknown)} (오타?)")
    cfg = deep_merge(cfg, {k: v for k, v in over.items() if k != "device"})
    cfg["device"] = {"name": device, "path": str(dpath), **(over.get("device") or {})}
    if cfg["device"]["name"] != device:
        raise ValueError(f"{dpath.name} 의 device.name 이 {device} 가 아님")
    return cfg
