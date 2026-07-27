from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_IDS = ["r10_linear", "r10_dense_tail", "r10_mid_balance"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select D3 RegMax10 candidates from COCO validation JSON files")
    parser.add_argument("--supervised-epochs", type=int, default=20)
    parser.add_argument("--split", default="coco500")
    parser.add_argument("--ids", default=",".join(DEFAULT_IDS))
    parser.add_argument("--json-dir", default="results/json")
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax10_candidate_decision.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def candidate_name(candidate_id: str, epochs: int) -> str:
    return f"d3_{candidate_id}_img576_e{epochs}"


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def metric(row: Dict[str, Any], *names: str) -> float:
    for name in names:
        value = row.get(name)
        if value is not None and value != "":
            try:
                return float(value)
            except Exception:
                pass
    return 0.0


def load_rows(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    json_dir = Path(args.json_dir)
    for cid in [x.strip() for x in args.ids.replace(";", ",").split(",") if x.strip()]:
        name = candidate_name(cid, args.supervised_epochs)
        path = json_dir / f"d3_gpu_candidate_val_{name}_{args.split}.json"
        data = read_json(path)
        result = data.get("row", {})
        rows.append(
            {
                "candidate_id": cid,
                "name": name,
                "split": args.split,
                "json": str(path),
                "status": result.get("status", "missing") if data else "missing",
                "map50": metric(result, "map50", "mAP50"),
                "map50_95": metric(result, "map50_95", "map5095", "mAP50_95"),
                "precision": metric(result, "precision", "mp"),
                "recall": metric(result, "recall", "mr"),
                "elapsed_sec": metric(result, "elapsed_sec"),
                "error": result.get("error", "") if data else "missing validation json",
            }
        )
    return rows


def append_csv(path: Path, rows: List[Dict[str, Any]], selected_for_kd: str) -> None:
    fields = [
        "timestamp",
        "split",
        "rank",
        "candidate_id",
        "name",
        "status",
        "map50",
        "map50_95",
        "precision",
        "recall",
        "selected_for_kd",
        "json",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        now = time.strftime("%F %T")
        for idx, row in enumerate(rows, 1):
            out = dict(row)
            out.update({"timestamp": now, "rank": idx, "selected_for_kd": selected_for_kd})
            writer.writerow(out)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 RegMax10 Candidate Decision",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Split: `{report['split']}`",
        f"- Selected for KD: `{report['selected_for_kd']}`",
        f"- TopK kept: `{', '.join(report['topk_kept'])}`",
        "",
        "## Ranking",
        "",
        "| Rank | Candidate | Status | mAP50 | mAP50-95 | Precision | Recall |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(report["ranked"], 1):
        lines.append(
            f"| {idx} | `{row['candidate_id']}` | `{row['status']}` | "
            f"{row['map50']:.6f} | {row['map50_95']:.6f} | {row['precision']:.6f} | {row['recall']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Rule",
            "",
            "- Rank by `mAP50-95`, then `mAP50`.",
            "- Only `status=passed` candidates are eligible for KD/full-gate promotion.",
            "- Missing or failed candidates remain in the table but are not eligible.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_rows(args)
    passed = [r for r in rows if r["status"] == "passed"]
    ranked = sorted(passed, key=lambda r: (r["map50_95"], r["map50"]), reverse=True)
    ranked.extend(r for r in rows if r["status"] != "passed")
    top = [r["candidate_id"] for r in ranked[: max(1, args.topk)] if r["status"] == "passed"]
    selected = top[0] if top else ""
    report = {
        "timestamp": time.strftime("%F %T"),
        "split": args.split,
        "selected_for_kd": selected,
        "topk_kept": top,
        "ranked": ranked,
        "inputs": vars(args),
    }
    out_json = Path(args.json or f"results/json/d3_regmax10_candidate_decision_{args.split}.json")
    out_md = Path(args.md or f"docs/report/d3_regmax10_candidate_decision_{args.split}.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(Path(args.csv), ranked, selected)
    write_md(out_md, report)
    print(json.dumps({"status": "passed", "selected_for_kd": selected, "topk_kept": top, "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))
    if not selected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

