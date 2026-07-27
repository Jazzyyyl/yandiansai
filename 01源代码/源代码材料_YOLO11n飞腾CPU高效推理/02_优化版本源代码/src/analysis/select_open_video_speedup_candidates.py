from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select open-video comparison candidates by speedup.")
    parser.add_argument("--matrix-json", default="results/json/open_video_candidate_screen_matrix.json")
    parser.add_argument("--threshold", type=float, default=6.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out-json", default="results/json/open_video_candidate_screen_top.json")
    parser.add_argument("--out-csv", default="results/raw_csv/open_video_candidate_screen_top.csv")
    parser.add_argument("--out-md", default="docs/report/open_video_candidate_screen_top.md")
    return parser.parse_args()


def fnum(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def main() -> None:
    args = parse_args()
    matrix = json.loads(Path(args.matrix_json).read_text(encoding="utf-8-sig"))
    rows = matrix.get("rows", [])
    passed = [row for row in rows if row.get("status") == "pass" and fnum(row.get("speedup")) >= args.threshold]
    ranked = sorted(rows, key=lambda row: fnum(row.get("speedup")), reverse=True)
    selected = ranked[: args.top_k]
    for row in ranked:
        row["threshold"] = args.threshold
        row["gate"] = "pass" if fnum(row.get("speedup")) >= args.threshold else "fail"
        row["selected_top_k"] = row in selected

    report = {
        "threshold": args.threshold,
        "top_k": args.top_k,
        "passed_count": len(passed),
        "selected_count": len([row for row in selected if row.get("gate") == "pass"]),
        "rows": ranked,
        "selected": selected,
    }

    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    keys = [
        "tag",
        "status",
        "baseline_ms",
        "baseline_fps",
        "optimized_ms",
        "optimized_fps",
        "speedup",
        "frames",
        "gate",
        "selected_top_k",
        "comparison_video",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in ranked:
            writer.writerow({k: row.get(k, "") for k in keys})

    lines = [
        "# Open Video Candidate Speedup Screen",
        "",
        f"Threshold: `{args.threshold:.2f}x`; selected top-k: `{args.top_k}`.",
        "",
        "| Rank | Scene | Gate | Baseline ms/FPS | Optimized ms/FPS | Speedup | Frames |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(ranked, 1):
        lines.append(
            f"| {idx} | {row.get('tag', '')} | {row.get('gate', '')} | "
            f"{fnum(row.get('baseline_ms')):.4f} / {fnum(row.get('baseline_fps')):.4f} | "
            f"{fnum(row.get('optimized_ms')):.4f} / {fnum(row.get('optimized_fps')):.4f} | "
            f"{fnum(row.get('speedup')):.4f}x | {int(fnum(row.get('frames')))} |"
        )
    lines += [
        "",
        "Final videos should be generated with the same tags that pass this screen.",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"passed_count={len(passed)} selected_pass_count={report['selected_count']}")
    print(f"wrote {out_json}")
    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()


