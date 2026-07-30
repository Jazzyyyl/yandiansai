#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the HALO-Core expert-remediation SHA-256 manifest.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.resolve() != output
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )
    rows: list[tuple[str, Path]] = [
        (path.relative_to(root).as_posix(), path) for path in files
    ]
    for path in args.external:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        rows.append((f"EXTERNAL/{resolved.name}", resolved))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(f"{sha256(path)}  {label}\n" for label, path in rows),
        encoding="utf-8",
        newline="\n",
    )
    print(f"WROTE {output} ({len(rows)} files)")


if __name__ == "__main__":
    main()
