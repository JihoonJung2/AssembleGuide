"""실험 재현성 기록: 언제·어떤 코드·어떤 데이터·어떤 환경으로 돌렸는지를 결과 yaml 에 남긴다.

규칙 (CLAUDE.md "실험 재현성 규칙")
- 결과 파일 이름은 `{이름}_{yymmdd_HHMM}` → `timestamp()`
- 결과 yaml 에 명령줄 옵션, git commit·dirty, 데이터 n_files·md5, 버전 → `run_info()`
- seed 는 random·numpy·torch 모두 고정 → `set_seed()`
- 가중치는 시각을 붙인 이름으로 저장하고 md5 기록 → `file_md5()`

    git0 = git_info()            # 실행 시작 시점의 코드 상태 (결과 파일이 생기기 전에)
    stamp = timestamp()
    set_seed(args.seed)
    ...
    save_yaml(out / f"exp_{stamp}.yaml", {**run_info(args, data={"d1": d1_dir}, git=git0), ...})
"""

from __future__ import annotations

import hashlib
import platform
import random
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTENT_HASH_LIMIT_MB = 500  # 이보다 큰 데이터는 내용 대신 (경로, 크기) 목록으로 지문


def timestamp() -> str:
    """결과 파일 이름용 시각 `yymmdd_HHMM`."""
    return datetime.now().strftime("%y%m%d_%H%M")


def set_seed(seed: int) -> None:
    """random, numpy, torch(+CUDA) 시드 고정."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git(*cmd: str, repo: Path) -> str:
    out = subprocess.run(
        ["git", *cmd], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=True
    )
    return out.stdout


def git_info(repo: Path = REPO_ROOT) -> dict:
    """현재 코드 상태: commit, branch, dirty(추적 중인 파일에 커밋 안 한 변경이 있나)."""
    try:
        # porcelain 줄은 "XY 경로" (XY 두 글자 + 공백) → 앞 공백을 지우면 안 된다
        status = _git("status", "--porcelain", "--untracked-files=no", repo=repo)
        changed = [line for line in status.splitlines() if line.strip()]
        return {
            "commit": _git("rev-parse", "HEAD", repo=repo).strip(),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD", repo=repo).strip(),
            "dirty": bool(changed),
            "dirty_files": [c[3:] for c in changed][:20],
        }
    except (OSError, subprocess.CalledProcessError) as e:
        return {"commit": None, "error": f"git 정보 없음: {e}"}


def file_md5(path: str | Path, chunk: int = 1 << 20) -> str:
    """파일 내용 md5."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def data_fingerprint(path: str | Path, pattern: str = "**/*") -> dict:
    """데이터 폴더(또는 파일)의 지문: 파일 수, 전체 크기, md5.

    전체가 CONTENT_HASH_LIMIT_MB 이하면 파일 내용까지,
    크면(원본 영상 등) (상대 경로, 크기) 목록으로 md5.
    """
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "error": "없음"}
    if path.is_file():
        return {"path": str(path), "n_files": 1, "md5": file_md5(path), "method": "content"}
    files = sorted(f for f in path.glob(pattern) if f.is_file())
    total = sum(f.stat().st_size for f in files)
    by_content = total <= CONTENT_HASH_LIMIT_MB * 2**20
    h = hashlib.md5()
    for f in files:
        rel = f.relative_to(path).as_posix()
        h.update(rel.encode())
        h.update(file_md5(f).encode() if by_content else str(f.stat().st_size).encode())
    return {
        "path": str(path),
        "n_files": len(files),
        "total_mb": round(total / 2**20, 1),
        "md5": h.hexdigest(),
        "method": "content" if by_content else "path+size",
    }


def env_info() -> dict:
    """실행 환경: 파이썬·라이브러리 버전, 장치."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "numpy": np.__version__,
    }
    # 패키지 정보에서 버전만 읽는다 (import 하지 않아 빠르고 조용함)
    for name, dists in (
        ("torch", ["torch"]),
        ("torchvision", ["torchvision"]),
        ("opencv", ["opencv-contrib-python", "opencv-python", "opencv-python-headless"]),
        ("ultralytics", ["ultralytics"]),
        ("mlflow", ["mlflow"]),
    ):
        for dist in dists:
            try:
                info[name] = metadata.version(dist)
                break
            except metadata.PackageNotFoundError:
                continue
    try:
        import torch

        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def to_plain(obj: Any) -> Any:
    """yaml 에 그대로 쓸 수 있는 값으로 (Path, numpy 숫자, tuple 등)."""
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    return str(obj)


def run_info(
    args: Any = None,
    data: dict[str, str | Path | list] | None = None,
    weights: dict[str, str | Path] | None = None,
    git: dict | None = None,
) -> dict:
    """결과 yaml 머리말: 시각, 명령줄 옵션 전부, git, 데이터 지문, 가중치 md5, 환경.

    git 은 실행 시작 때 git_info() 로 받아 넘긴다 (실행 중 생긴 파일이 섞이지 않게).
    없으면 지금 상태.
    data 값이 목록이면 각각 지문을 낸다.
    """
    fp = {}
    for name, p in (data or {}).items():
        fp[name] = [data_fingerprint(x) for x in p] if isinstance(p, list) else data_fingerprint(p)
    w = {
        name: {"path": str(p), "md5": file_md5(p) if Path(p).exists() else None}
        for name, p in (weights or {}).items()
    }
    return to_plain(
        {
            "time": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "args": vars(args) if args is not None else {},
            "git": git if git is not None else git_info(),
            "data": fp,
            "weights": w,
            "env": env_info(),
        }
    )


def save_yaml(path: str | Path, data: dict) -> None:
    """yaml 저장 (한글 그대로, 키 순서 유지)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(to_plain(data), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
