"""실험 재현성 기록(run_info) 테스트."""

import argparse
import re
from pathlib import Path

import numpy as np

from assembleguide.common.run_info import (
    REPO_ROOT,
    data_fingerprint,
    git_info,
    run_info,
    set_seed,
    timestamp,
    to_plain,
)


def test_timestamp_format():
    assert re.fullmatch(r"\d{6}_\d{4}", timestamp())


def test_seed_repeatable():
    set_seed(3)
    a = np.random.rand(3)
    set_seed(3)
    assert np.allclose(a, np.random.rand(3))


def test_fingerprint_changes_with_content(tmp_path: Path):
    (tmp_path / "a.txt").write_text("1")
    f1 = data_fingerprint(tmp_path)
    assert f1["n_files"] == 1 and f1["method"] == "content"
    assert data_fingerprint(tmp_path)["md5"] == f1["md5"]  # 같은 데이터 → 같은 지문
    (tmp_path / "a.txt").write_text("2")
    assert data_fingerprint(tmp_path)["md5"] != f1["md5"]  # 내용 바뀌면 다른 지문


def test_git_info_paths_not_truncated():
    """dirty_files 경로가 잘리지 않았는지 (첫 글자가 빠지던 버그)."""
    g = git_info()
    assert "commit" in g
    for f in g.get("dirty_files", []):
        assert f == f.strip()
        assert (REPO_ROOT / f).parent.exists()  # 잘리면 "xperiments/..." 처럼 없는 폴더가 됨


def test_run_info_is_plain(tmp_path: Path):
    args = argparse.Namespace(seed=0, out=Path("x"), shots=[1, 3])
    info = run_info(args, data={"d": tmp_path}, git={"commit": "abc", "dirty": False})
    assert info["args"] == {"seed": 0, "out": "x", "shots": [1, 3]}
    assert info["git"]["commit"] == "abc"
    assert "python" in info["env"]
    assert to_plain({"a": np.float32(1.5), "b": (1, 2)}) == {"a": 1.5, "b": [1, 2]}
