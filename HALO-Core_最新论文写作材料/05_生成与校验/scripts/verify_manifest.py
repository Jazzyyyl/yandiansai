#!/usr/bin/env python3
"""校验 HALO-Core 最新论文写作材料包的完整性。"""

from __future__ import annotations

import hashlib
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PACKAGE_ROOT / "MANIFEST.sha256"
IGNORED = {"MANIFEST.sha256"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not MANIFEST.is_file():
        print(f"FAIL: 找不到 {MANIFEST}")
        return 1

    expected: dict[str, str] = {}
    for line_number, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            digest, relative = line.split("  ", 1)
        except ValueError:
            print(f"FAIL: 清单第 {line_number} 行格式错误")
            return 1
        expected[relative] = digest

    actual_files = {
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("*")
        if path.is_file() and path.relative_to(PACKAGE_ROOT).as_posix() not in IGNORED
    }
    expected_files = set(expected)

    missing = sorted(expected_files - actual_files)
    extra = sorted(actual_files - expected_files)
    mismatched: list[str] = []
    for relative in sorted(expected_files & actual_files):
        if sha256(PACKAGE_ROOT / relative) != expected[relative]:
            mismatched.append(relative)

    if missing:
        print("FAIL: 缺少文件")
        print("\n".join(f"  - {item}" for item in missing))
    if extra:
        print("FAIL: 清单外文件")
        print("\n".join(f"  - {item}" for item in extra))
    if mismatched:
        print("FAIL: SHA-256 不匹配")
        print("\n".join(f"  - {item}" for item in mismatched))
    if missing or extra or mismatched:
        return 1

    print(f"PASS: {len(expected)} 个文件均存在且 SHA-256 匹配。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
