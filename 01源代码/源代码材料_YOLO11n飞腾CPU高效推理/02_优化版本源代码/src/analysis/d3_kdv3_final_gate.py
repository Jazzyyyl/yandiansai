from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D3 KDv3 accuracy/speed gate and main-branch decision")
    parser.add_argument("--candidate-name", required=True)
    parser.add_argument("--candidate-coco1000-json", required=True)
    parser.add_argument("--candidate-full-json", default="")
    parser.add_argument("--diagnosis-json", default="")
    parser.add_argument("--candidate-diagnosis-name", default="")
    parser.add_argument("--r12-coco1000-json", default="results/json/d3_goal_val_r12_traincenters_coco1000.json")
    parser.add_argument("--kdv2-coco1000-json", default="results/json/d3_goal_val_new_r10_train_like_kdv2_e5ft10_coco1000.json")
    parser.add_argument("--r12-full-json", default="results/json/d3_goal_val_r12_traincenters_cocofull.json")
    parser.add_argument("--kdv2-full-json", default="results/json/d3_goal_val_new_r10_train_like_kdv2_e5ft10_cocofull.json")
    parser.add_argument("--r12-diagnosis-name", default="r12_traincenters")
    parser.add_argument("--kdv2-diagnosis-name", default="new_r10_train_like_kdv2_e5ft10")
    parser.add_argument("--tensor-json", default="")
    parser.add_argument("--video-json", default="")
    parser.add_argument("--consistency-json", default="")
    parser.add_argument("--subset-map50-loss-vs-kdv2", type=float, default=0.003)
    parser.add_argument("--subset-map5095-min", type=float, default=0.360)
    parser.add_argument("--subset-ap90-min", type=float, default=0.165)
    parser.add_argument("--subset-ap75-min", type=float, default=0.393)
    parser.add_argument("--full-map5095-gap-a", type=float, default=0.002)
    parser.add_argument("--full-map5095-gap-b", type=float, default=0.005)
    parser.add_argument("--speedup-vs-r12-min", type=float, default=1.05)
    parser.add_argument("--candidate-video-ms-max", type=float, default=36.8)
    parser.add_argument("--r12-video-ms", type=float, default=38.8569)
    parser.add_argument("--consistency-match-ratio-min", type=float, default=0.999)
    parser.add_argument("--consistency-mean-iou-min", type=float, default=0.990)
    parser.add_argument("--consistency-class-mismatch-max", type=int, default=0)
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_kdv3_final_gate.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def metric(data: Dict[str, Any], *names: str, default: float = 0.0) -> float:
    row = data.get("row", data)
    for name in names:
        value = row.get(name)
        if value is not None and value != "":
            try:
                return float(value)
            except Exception:
                pass
    metrics = data.get("metrics", {})
    for name in names:
        value = metrics.get(name)
        if value is not None and value != "":
            try:
                return float(value)
            except Exception:
                pass
    return default


def status(data: Dict[str, Any]) -> str:
    if not data:
        return "missing"
    return str(data.get("row", data).get("status", "passed"))


def find_diagnosis_candidate(data: Dict[str, Any], name: str) -> Dict[str, Any]:
    if not data or not name:
        return {}
    for item in data.get("candidates", []):
        if item.get("name") == name:
            return item
    return {}


def diagnosis_metrics(item: Dict[str, Any]) -> Dict[str, float]:
    if not item:
        return {}
    metrics = item.get("metrics", {})
    iou_ap = item.get("iou_ap", {})
    slices = item.get("slices", {})
    area = slices.get("area", {})
    dfl = slices.get("dfl_distance", {})
    return {
        "diag_map50": float(metrics.get("map50", 0.0) or 0.0),
        "diag_map5095": float(metrics.get("map5095", 0.0) or 0.0),
        "ap75": float(iou_ap.get("ap_iou_0.75", metrics.get("map75", 0.0)) or 0.0),
        "ap90": float(iou_ap.get("ap_iou_0.90", 0.0) or 0.0),
        "small_map5095": float(area.get("small_lt32sq", {}).get("map5095", metrics.get("map_small", 0.0)) or 0.0),
        "dfl_7_9_map5095": float(dfl.get("dfl_7_9", {}).get("map5095", 0.0) or 0.0),
    }


def tensor_total_ms(data: Dict[str, Any]) -> float:
    if not data:
        return 0.0
    try:
        return float(data["timing"]["total"]["mean_ms"])
    except Exception:
        return 0.0


def video_total_ms(data: Dict[str, Any]) -> float:
    if not data:
        return 0.0
    row = data.get("best") or (data.get("rows") or [{}])[0]
    if "total_mean_ms" in row:
        return float(row.get("total_mean_ms") or 0.0)
    try:
        return float(row["timing"]["total"]["mean_ms"])
    except Exception:
        return 0.0


def consistency_summary(data: Dict[str, Any]) -> Dict[str, float]:
    if not data:
        return {}
    summary = data.get("summary", {})
    return {
        "match_ratio": float(summary.get("match_ratio_vs_min_count", 0.0) or 0.0),
        "mean_iou": float(summary.get("mean_iou", 0.0) or 0.0),
        "class_mismatch": float(summary.get("class_mismatch_candidates", 0.0) or 0.0),
    }


def gate_item(name: str, passed: Optional[bool], value: Any, threshold: str, note: str = "") -> Dict[str, Any]:
    if passed is None:
        result = "missing"
    else:
        result = "passed" if passed else "failed"
    return {"name": name, "result": result, "value": value, "threshold": threshold, "note": note}


def write_md(path: Path, report: Dict[str, Any]) -> None:
    candidate = report["candidate"]
    baselines = report["baselines"]
    gates = report["gates"]
    decision = report["decision"]
    lines = [
        "# D3 KDv3 Final Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Candidate: `{candidate['name']}`",
        f"- Decision: `{decision['label']}`",
        f"- Tier: `{decision['tier']}`",
        f"- Reason: {decision['reason']}",
        "",
        "## Candidate Metrics",
        "",
        f"- COCO1000 mAP50: `{candidate.get('subset_map50', 0.0):.6f}`",
        f"- COCO1000 mAP50-95: `{candidate.get('subset_map5095', 0.0):.6f}`",
        f"- COCO1000 AP75 / AP90: `{candidate.get('ap75', 0.0):.6f}` / `{candidate.get('ap90', 0.0):.6f}`",
        f"- Full COCO mAP50: `{candidate.get('full_map50', 0.0):.6f}`",
        f"- Full COCO mAP50-95: `{candidate.get('full_map5095', 0.0):.6f}`",
        f"- Tensor total ms: `{candidate.get('tensor_ms', 0.0):.4f}`",
        f"- Video total ms: `{candidate.get('video_ms', 0.0):.4f}`",
        f"- Tail consistency match / IoU / class mismatch: `{candidate.get('consistency_match_ratio', 0.0):.6f}` / `{candidate.get('consistency_mean_iou', 0.0):.6f}` / `{candidate.get('consistency_class_mismatch', 0.0):.0f}`",
        "",
        "## Baselines",
        "",
        f"- R12 COCO1000 mAP50-95: `{baselines['r12_subset_map5095']:.6f}`",
        f"- KDv2a COCO1000 mAP50-95: `{baselines['kdv2_subset_map5095']:.6f}`",
        f"- R12 full mAP50 / mAP50-95: `{baselines['r12_full_map50']:.6f}` / `{baselines['r12_full_map5095']:.6f}`",
        f"- KDv2a full mAP50 / mAP50-95: `{baselines['kdv2_full_map50']:.6f}` / `{baselines['kdv2_full_map5095']:.6f}`",
        f"- R12 video ms baseline: `{baselines['r12_video_ms']:.4f}`",
        "",
        "## Gate Checklist",
        "",
        "| Gate | Result | Value | Threshold | Note |",
        "|---|---|---:|---|---|",
    ]
    for item in gates:
        lines.append(f"| `{item['name']}` | `{item['result']}` | `{item['value']}` | {item['threshold']} | {item.get('note', '')} |")
    lines.extend(
        [
            "",
            "## Policy",
            "",
            "- `promote_main_branch`: full COCO reaches A tier and deploy gates pass.",
            "- `deliverable_innovation_candidate`: full COCO reaches B tier and deploy gates pass.",
            "- `promote_to_full_eval`: subset/AP90 gate passes but full COCO is not available yet.",
            "- `accuracy_pass_waiting_deploy_gate`: accuracy passes but Phytium deploy evidence is missing.",
            "- `ablation_only`: keep as a documented experiment, but do not replace KDv2a/main branch.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_csv(path: Path, report: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "candidate",
        "decision",
        "tier",
        "subset_map50",
        "subset_map5095",
        "ap75",
        "ap90",
        "full_map50",
        "full_map5095",
        "tensor_ms",
        "video_ms",
        "consistency_match_ratio",
        "consistency_mean_iou",
        "consistency_class_mismatch",
        "reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    row = {
        "timestamp": report["timestamp"],
        "candidate": report["candidate"]["name"],
        "decision": report["decision"]["label"],
        "tier": report["decision"]["tier"],
        "reason": report["decision"]["reason"],
    }
    row.update({k: report["candidate"].get(k, "") for k in fields if k not in row})
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def decide(gates: List[Dict[str, Any]], full_present: bool, deploy_present: bool, tier: str) -> Dict[str, str]:
    failed = [g["name"] for g in gates if g["result"] == "failed"]
    missing = [g["name"] for g in gates if g["result"] == "missing"]
    subset_required = {"subset_status", "subset_map50_vs_kdv2", "subset_map5095_min", "ap75", "ap90"}
    missing_subset = [name for name in missing if name in subset_required]
    subset_failed = any(name.startswith("subset") or name in {"ap75", "ap90"} for name in failed)
    deploy_failed = any(name.startswith("deploy") or name.startswith("consistency") for name in failed)
    full_failed = any(name.startswith("full") for name in failed)
    if missing_subset:
        return {"label": "waiting_for_subset_results", "tier": "pending_subset", "reason": f"missing required subset/AP evidence: {', '.join(missing_subset)}"}
    if subset_failed:
        return {"label": "ablation_only", "tier": "C", "reason": f"subset/AP gate failed: {', '.join(failed)}"}
    if not full_present:
        return {"label": "promote_to_full_eval", "tier": "pending_full", "reason": "subset/AP gates passed or are sufficient for next full-COCO evaluation"}
    if full_failed or tier == "C":
        return {"label": "ablation_only", "tier": "C", "reason": f"full-COCO tier failed: {', '.join(failed)}"}
    if deploy_failed:
        return {"label": "ablation_only", "tier": tier, "reason": f"deploy gate failed: {', '.join(failed)}"}
    if not deploy_present:
        return {"label": "accuracy_pass_waiting_deploy_gate", "tier": tier, "reason": "accuracy tier passed but Phytium deploy evidence is missing"}
    if tier == "A":
        return {"label": "promote_main_branch", "tier": "A", "reason": "A-tier full COCO and deploy gates passed"}
    return {"label": "deliverable_innovation_candidate", "tier": "B", "reason": "B-tier full COCO and deploy gates passed"}


def main() -> None:
    args = parse_args()
    candidate_subset = read_json(args.candidate_coco1000_json)
    candidate_full = read_json(args.candidate_full_json)
    r12_subset = read_json(args.r12_coco1000_json)
    kdv2_subset = read_json(args.kdv2_coco1000_json)
    r12_full = read_json(args.r12_full_json)
    kdv2_full = read_json(args.kdv2_full_json)
    diagnosis = read_json(args.diagnosis_json)
    tensor = read_json(args.tensor_json)
    video = read_json(args.video_json)
    consistency = read_json(args.consistency_json)

    diag_name = args.candidate_diagnosis_name or args.candidate_name
    candidate_diag = diagnosis_metrics(find_diagnosis_candidate(diagnosis, diag_name))
    r12_diag = diagnosis_metrics(find_diagnosis_candidate(diagnosis, args.r12_diagnosis_name))
    kdv2_diag = diagnosis_metrics(find_diagnosis_candidate(diagnosis, args.kdv2_diagnosis_name))

    subset_map50 = metric(candidate_subset, "map50")
    subset_map5095 = metric(candidate_subset, "map50_95", "map5095")
    full_map50 = metric(candidate_full, "map50")
    full_map5095 = metric(candidate_full, "map50_95", "map5095")
    kdv2_subset_map50 = metric(kdv2_subset, "map50")
    kdv2_subset_map5095 = metric(kdv2_subset, "map50_95", "map5095")
    r12_full_map50 = metric(r12_full, "map50")
    r12_full_map5095 = metric(r12_full, "map50_95", "map5095")

    tensor_ms = tensor_total_ms(tensor)
    video_ms = video_total_ms(video)
    cons = consistency_summary(consistency)
    speedup_vs_r12 = args.r12_video_ms / video_ms if video_ms > 0 else 0.0

    ap75 = candidate_diag.get("ap75", 0.0)
    ap90 = candidate_diag.get("ap90", 0.0)
    full_present = bool(candidate_full)
    deploy_present = bool(tensor or video or consistency)

    full_gap = r12_full_map5095 - full_map5095 if full_present else 0.0
    if full_present and full_map50 >= r12_full_map50 and full_gap <= args.full_map5095_gap_a:
        tier = "A"
    elif full_present and full_map50 >= r12_full_map50 and full_gap <= args.full_map5095_gap_b:
        tier = "B"
    elif full_present:
        tier = "C"
    else:
        tier = "pending_full"

    gates = [
        gate_item("subset_status", status(candidate_subset) == "passed" if candidate_subset else None, status(candidate_subset), "`passed`"),
        gate_item(
            "subset_map50_vs_kdv2",
            subset_map50 >= kdv2_subset_map50 - args.subset_map50_loss_vs_kdv2 if candidate_subset and kdv2_subset else None,
            f"{subset_map50:.6f}",
            f">= KDv2a - {args.subset_map50_loss_vs_kdv2:.3f}",
            f"KDv2a={kdv2_subset_map50:.6f}",
        ),
        gate_item(
            "subset_map5095_min",
            subset_map5095 >= args.subset_map5095_min if candidate_subset else None,
            f"{subset_map5095:.6f}",
            f">= {args.subset_map5095_min:.6f}",
        ),
        gate_item("ap75", ap75 >= args.subset_ap75_min if candidate_diag else None, f"{ap75:.6f}", f">= {args.subset_ap75_min:.6f}"),
        gate_item("ap90", ap90 >= args.subset_ap90_min if candidate_diag else None, f"{ap90:.6f}", f">= {args.subset_ap90_min:.6f}"),
        gate_item("full_status", status(candidate_full) == "passed" if candidate_full else None, status(candidate_full), "`passed`"),
        gate_item(
            "full_map50_vs_r12",
            full_map50 >= r12_full_map50 if full_present and r12_full else None,
            f"{full_map50:.6f}",
            f">= R12 {r12_full_map50:.6f}",
        ),
        gate_item(
            "full_map5095_tier",
            tier in {"A", "B"} if full_present else None,
            f"gap={full_gap:.6f}",
            f"A<= {args.full_map5095_gap_a:.6f}; B<= {args.full_map5095_gap_b:.6f}",
            f"tier={tier}",
        ),
        gate_item(
            "deploy_video_speedup_vs_r12",
            speedup_vs_r12 >= args.speedup_vs_r12_min if video else None,
            f"{speedup_vs_r12:.4f}x",
            f">= {args.speedup_vs_r12_min:.4f}x",
        ),
        gate_item(
            "deploy_video_ms",
            video_ms <= args.candidate_video_ms_max if video else None,
            f"{video_ms:.4f}",
            f"<= {args.candidate_video_ms_max:.4f}",
        ),
        gate_item("deploy_tensor_ms", tensor_ms > 0 if tensor else None, f"{tensor_ms:.4f}", "> 0"),
        gate_item(
            "consistency_match_ratio",
            cons.get("match_ratio", 0.0) >= args.consistency_match_ratio_min if consistency else None,
            f"{cons.get('match_ratio', 0.0):.6f}",
            f">= {args.consistency_match_ratio_min:.6f}",
        ),
        gate_item(
            "consistency_mean_iou",
            cons.get("mean_iou", 0.0) >= args.consistency_mean_iou_min if consistency else None,
            f"{cons.get('mean_iou', 0.0):.6f}",
            f">= {args.consistency_mean_iou_min:.6f}",
        ),
        gate_item(
            "consistency_class_mismatch",
            cons.get("class_mismatch", 0.0) <= args.consistency_class_mismatch_max if consistency else None,
            f"{cons.get('class_mismatch', 0.0):.0f}",
            f"<= {args.consistency_class_mismatch_max}",
        ),
    ]

    report = {
        "timestamp": time.strftime("%F %T"),
        "inputs": vars(args),
        "candidate": {
            "name": args.candidate_name,
            "subset_status": status(candidate_subset),
            "subset_map50": subset_map50,
            "subset_map5095": subset_map5095,
            "full_status": status(candidate_full),
            "full_map50": full_map50,
            "full_map5095": full_map5095,
            "ap75": ap75,
            "ap90": ap90,
            "small_map5095": candidate_diag.get("small_map5095", 0.0),
            "dfl_7_9_map5095": candidate_diag.get("dfl_7_9_map5095", 0.0),
            "tensor_ms": tensor_ms,
            "video_ms": video_ms,
            "video_speedup_vs_r12": speedup_vs_r12,
            "consistency_match_ratio": cons.get("match_ratio", 0.0),
            "consistency_mean_iou": cons.get("mean_iou", 0.0),
            "consistency_class_mismatch": cons.get("class_mismatch", 0.0),
        },
        "baselines": {
            "r12_subset_map50": metric(r12_subset, "map50"),
            "r12_subset_map5095": metric(r12_subset, "map50_95", "map5095"),
            "kdv2_subset_map50": kdv2_subset_map50,
            "kdv2_subset_map5095": kdv2_subset_map5095,
            "r12_full_map50": r12_full_map50,
            "r12_full_map5095": r12_full_map5095,
            "kdv2_full_map50": metric(kdv2_full, "map50"),
            "kdv2_full_map5095": metric(kdv2_full, "map50_95", "map5095"),
            "r12_ap75": r12_diag.get("ap75", 0.0),
            "r12_ap90": r12_diag.get("ap90", 0.0),
            "kdv2_ap75": kdv2_diag.get("ap75", 0.0),
            "kdv2_ap90": kdv2_diag.get("ap90", 0.0),
            "r12_video_ms": args.r12_video_ms,
        },
        "gates": gates,
    }
    report["decision"] = decide(gates, full_present=full_present, deploy_present=deploy_present, tier=tier)

    out_json = Path(args.json or f"results/json/d3_kdv3_final_gate_{args.candidate_name}.json")
    out_md = Path(args.md or f"docs/report/d3_kdv3_final_gate_{args.candidate_name}.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(Path(args.csv), report)
    write_md(out_md, report)
    print(json.dumps({"status": "passed", "decision": report["decision"], "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

