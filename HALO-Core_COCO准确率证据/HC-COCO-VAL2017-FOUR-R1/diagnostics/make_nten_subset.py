from __future__ import annotations

import argparse
import struct
from pathlib import Path


MAGIC = 0x4E54454E


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as src:
        header = src.read(20)
        magic, count, width, height, channels = struct.unpack("<IIIII", header)
        if magic != MAGIC or args.limit <= 0 or args.limit > count:
            raise ValueError("invalid NTEN source/limit")
        bytes_per_tensor = width * height * channels * 4
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as dst:
            dst.write(struct.pack("<IIIII", magic, args.limit, width, height, channels))
            remaining = args.limit * bytes_per_tensor
            while remaining:
                chunk = src.read(min(remaining, 8 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError("truncated NTEN source")
                dst.write(chunk)
                remaining -= len(chunk)
    if output.stat().st_size != 20 + args.limit * bytes_per_tensor:
        raise RuntimeError("subset size gate failed")


if __name__ == "__main__":
    main()
