"""Standalone demonstration of geometry and AR modules."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_demo(title, script):
    print("\n" + "=" * 65, flush=True)
    print(title, flush=True)
    print("=" * 65, flush=True)

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script),
        ],
        cwd=ROOT,
    )

    if result.returncode != 0:
        print("[ERROR] Demo execution failed")
        return False

    print("[OK] Demo execution completed")
    return True


def main():
    demos = [
        (
            "DEMO 1: Board, Change, Layer and AR",
            "check_geometry.py",
        ),
        (
            "DEMO 2: Height-aware Geometry Correction",
            "check_geometry_correction.py",
        ),
        (
            "DEMO 3: Same-color Stack Safety",
            "check_same_color.py",
        ),
    ]

    print("=" * 65)
    print("ASSEMBLEGUIDE - STANDALONE GEOMETRY DEMO")
    print("=" * 65)

    completed = 0

    for title, script in demos:
        success = run_demo(title, script)

        if success:
            completed += 1

    print("\n" + "=" * 65)
    print("DEMO SUMMARY")
    print("=" * 65)

    print(f"Completed demos: {completed}/{len(demos)}")
    print("AR images: results/geometry/")
    print("Same-color images: results/same_color/")
    print("Input type: Synthetic scenes")

    if completed == len(demos):
        print("ALL DEMOS COMPLETED")
        return 0

    print("SOME DEMOS FAILED")
    return 1


if __name__ == "__main__":
    # 옵션 없음: --help 는 설명만 보여주고 끝냄 (실수로 실행돼 결과 파일을 쓰지 않게)
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.exit(main())
