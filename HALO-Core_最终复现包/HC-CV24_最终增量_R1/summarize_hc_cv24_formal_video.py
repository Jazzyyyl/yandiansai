#!/usr/bin/env python3
"""Summarize the HC-CV24 parent-vs-final complete-video gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path


SCENES = ("hanoi_traffic", "north_beach_roundabout", "slovenska_street")
ROUTES = ("parent", "final")
RESTARTS = (1, 2, 3)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cv(values: list[float]) -> float:
    mean = statistics.fmean(values)
    return statistics.pstdev(values) / mean * 100.0 if mean else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--video-out", type=Path, required=True)
    parser.add_argument("--hc24-summary", type=Path, required=True)
    parser.add_argument("--parent-param", type=Path, required=True)
    parser.add_argument("--final-param", type=Path, required=True)
    parser.add_argument("--model-bin", type=Path, required=True)
    args = parser.parse_args()

    hc24 = read(args.hc24_summary)
    selected = hc24["selected_variant"]
    if selected == hc24["baseline_variant"]:
        raise ValueError("HC-CV24 selected no final optimization; formal launch should have been skipped")

    scenes: list[dict[str, object]] = []
    for scene in SCENES:
        source = read(args.out_dir / "meta" / f"{scene}.json")
        route_reports: dict[str, object] = {}
        for route in ROUTES:
            raw_rows = []
            for restart in RESTARTS:
                stem = f"{scene}_{route}_rep{restart}"
                report_path = args.out_dir / "raw" / f"{stem}.json"
                probe_path = args.out_dir / "raw" / f"{stem}.ffprobe.json"
                wall_path = args.out_dir / "raw" / f"{stem}.wall.json"
                report, probe, wall = read(report_path), read(probe_path), read(wall_path)
                stream = probe["streams"][0]
                output_frames = int(stream.get("nb_read_frames") or 0)
                video = args.video_out / f"{stem}.mp4"
                row = {
                    "restart": restart,
                    "frames": int(report["frames"]),
                    "output_frames": output_frames,
                    "reader_status": int(report["reader_status"]),
                    "writer_status": int(report["writer_status"]),
                    "inference_mean_ms": float(report["timing"]["inference"]["mean_ms"]),
                    "inference_p50_ms": float(report["timing"]["inference"]["p50_ms"]),
                    "inference_p95_ms": float(report["timing"]["inference"]["p95_ms"]),
                    "total_mean_ms": float(report["timing"]["total"]["mean_ms"]),
                    "total_p50_ms": float(report["timing"]["total"]["p50_ms"]),
                    "total_p95_ms": float(report["timing"]["total"]["p95_ms"]),
                    "preprocess_mean_ms": float(report["timing"]["preprocess"]["mean_ms"]),
                    "decode_mean_ms": float(report["timing"]["decode"]["mean_ms"]),
                    "nms_mean_ms": float(report["timing"]["nms"]["mean_ms"]),
                    "draw_mean_ms": float(report["timing"]["draw"]["mean_ms"]),
                    "encode_mean_ms": float(report["timing"]["encode"]["mean_ms"]),
                    "fps_mean": float(report["fps_mean"]),
                    "wall_ms": float(wall["wall_ms_including_warmup_and_encoder_finalize"]),
                    "fps_wall": float(wall["fps_wall"]),
                    "mean_candidates": float(report["mean_candidates"]),
                    "mean_kept": float(report["mean_kept"]),
                    "report_sha256": sha256(report_path),
                    "output_video_sha256": sha256(video),
                }
                row["complete"] = (
                    row["frames"] == int(source["source_frames"]) == row["output_frames"]
                    and row["reader_status"] == 0
                    and row["writer_status"] == 0
                    and video.stat().st_size > 0
                )
                raw_rows.append(row)
            inference = [float(row["inference_mean_ms"]) for row in raw_rows]
            totals = [float(row["total_mean_ms"]) for row in raw_rows]
            route_reports[route] = {
                "raw": raw_rows,
                "inference_mean_ms": statistics.fmean(inference),
                "inference_p50_ms": statistics.fmean(float(row["inference_p50_ms"]) for row in raw_rows),
                "inference_p95_ms": statistics.fmean(float(row["inference_p95_ms"]) for row in raw_rows),
                "inference_restart_cv_percent": cv(inference),
                "total_mean_ms": statistics.fmean(totals),
                "total_p50_ms": statistics.fmean(float(row["total_p50_ms"]) for row in raw_rows),
                "total_p95_ms": statistics.fmean(float(row["total_p95_ms"]) for row in raw_rows),
                "total_restart_cv_percent": cv(totals),
                "fps_wall": statistics.fmean(float(row["fps_wall"]) for row in raw_rows),
                "all_complete": all(bool(row["complete"]) for row in raw_rows),
            }

        parent = route_reports["parent"]
        final = route_reports["final"]
        paired_savings = [
            float(parent["raw"][index]["inference_mean_ms"])
            - float(final["raw"][index]["inference_mean_ms"])
            for index in range(3)
        ]
        frame_parent = args.out_dir / "framemd5" / f"{scene}_parent_rep1.framemd5"
        frame_final = args.out_dir / "framemd5" / f"{scene}_final_rep1.framemd5"
        decoded_frames_identical = frame_parent.read_bytes() == frame_final.read_bytes()
        comparison = {
            "inference_save_ms": float(parent["inference_mean_ms"]) - float(final["inference_mean_ms"]),
            "inference_speedup": float(parent["inference_mean_ms"]) / float(final["inference_mean_ms"]),
            "inference_p95_regression_percent": (
                float(final["inference_p95_ms"]) / float(parent["inference_p95_ms"]) - 1.0
            )
            * 100.0,
            "complete_mean_speedup": float(parent["total_mean_ms"]) / float(final["total_mean_ms"]),
            "complete_mean_regression_percent": (
                float(final["total_mean_ms"]) / float(parent["total_mean_ms"]) - 1.0
            )
            * 100.0,
            "complete_p95_regression_percent": (
                float(final["total_p95_ms"]) / float(parent["total_p95_ms"]) - 1.0
            )
            * 100.0,
            "paired_inference_savings_ms": paired_savings,
            "paired_inference_wins": sum(value > 0 for value in paired_savings),
            "decoded_rep1_frames_identical": decoded_frames_identical,
            "parent_framemd5_sha256": sha256(frame_parent),
            "final_framemd5_sha256": sha256(frame_final),
        }
        scenes.append({"scene": scene, "source": source, "routes": route_reports, "comparison": comparison})

    total_frames = sum(int(scene["source"]["source_frames"]) for scene in scenes)

    def weighted(route: str, metric: str) -> float:
        return sum(
            float(scene["routes"][route][metric]) * int(scene["source"]["source_frames"])
            for scene in scenes
        ) / total_frames

    overall = {
        "source_frames_per_route_per_restart": total_frames,
        "measured_frames_all_runs": total_frames * len(ROUTES) * len(RESTARTS),
        "parent_weighted_inference_mean_ms": weighted("parent", "inference_mean_ms"),
        "final_weighted_inference_mean_ms": weighted("final", "inference_mean_ms"),
        "parent_weighted_total_mean_ms": weighted("parent", "total_mean_ms"),
        "final_weighted_total_mean_ms": weighted("final", "total_mean_ms"),
        "parent_weighted_total_p95_ms": weighted("parent", "total_p95_ms"),
        "final_weighted_total_p95_ms": weighted("final", "total_p95_ms"),
    }
    overall["weighted_inference_save_ms"] = (
        overall["parent_weighted_inference_mean_ms"] - overall["final_weighted_inference_mean_ms"]
    )
    overall["weighted_inference_speedup"] = (
        overall["parent_weighted_inference_mean_ms"] / overall["final_weighted_inference_mean_ms"]
    )
    overall["weighted_complete_speedup"] = (
        overall["parent_weighted_total_mean_ms"] / overall["final_weighted_total_mean_ms"]
    )

    fixed_correctness = hc24["correctness"][selected]["byte_identical_to_000"]
    gates = {
        "fixed_synthetic_probe_output_byte_identical": bool(fixed_correctness),
        "representative_decoded_video_frames_identical": all(
            bool(scene["comparison"]["decoded_rep1_frames_identical"]) for scene in scenes
        ),
        "weighted_inference_save_ge_0p15_ms": overall["weighted_inference_save_ms"] >= 0.15,
        "each_scene_inference_save_positive": all(
            float(scene["comparison"]["inference_save_ms"]) > 0 for scene in scenes
        ),
        "each_scene_paired_inference_wins_3_of_3": all(
            int(scene["comparison"]["paired_inference_wins"]) == 3 for scene in scenes
        ),
        "each_scene_inference_p95_non_regress": all(
            float(scene["comparison"]["inference_p95_regression_percent"]) <= 0 for scene in scenes
        ),
        "each_scene_complete_mean_non_regress": all(
            float(scene["comparison"]["complete_mean_regression_percent"]) <= 0 for scene in scenes
        ),
        "each_scene_complete_p95_regression_le_0p5_percent": all(
            float(scene["comparison"]["complete_p95_regression_percent"]) <= 0.5 for scene in scenes
        ),
        "restart_cv_le_2_percent": all(
            float(scene["routes"][route][metric]) <= 2.0
            for scene in scenes
            for route in ROUTES
            for metric in ("inference_restart_cv_percent", "total_restart_cv_percent")
        ),
        "all_source_and_output_frames_complete": all(
            bool(scene["routes"][route]["all_complete"]) for scene in scenes for route in ROUTES
        ),
    }
    passed = all(gates.values())
    report = {
        "schema_version": 1,
        "timestamp": time.strftime("%FT%T%z"),
        "experiment_id": "HC-CV24-FORMAL-VIDEO-R1",
        "status": "PASS" if passed else "FAIL",
        "decision": "KEEP_FINAL" if passed else "HOLD_FINAL",
        "selected_variant": selected,
        "measurement_scope": "full source video: read + preprocess + inference + decode + NMS + draw + encode",
        "protocol": {
            "scenes": list(SCENES),
            "routes": list(ROUTES),
            "restarts": 3,
            "paired_order": ["parent,final", "final,parent", "parent,final"],
            "input_size": 640,
            "threads": 8,
            "preprocess_threads": 8,
            "omp_num_threads": 2,
            "affinity": "0-7",
            "packing": 1,
            "warmup": 5,
            "draw": True,
            "encode": True,
        },
        "artifacts": {
            "parent_param": {"path": str(args.parent_param), "sha256": sha256(args.parent_param)},
            "final_param": {"path": str(args.final_param), "sha256": sha256(args.final_param)},
            "model_bin": {"path": str(args.model_bin), "sha256": sha256(args.model_bin)},
            "hc24_summary": {"path": str(args.hc24_summary), "sha256": sha256(args.hc24_summary)},
            "parent_runner": {
                "path": str(args.out_dir / "bin" / "halo_video_e2e_parent"),
                "sha256": sha256(args.out_dir / "bin" / "halo_video_e2e_parent"),
            },
            "final_runner": {
                "path": str(args.out_dir / "bin" / "halo_video_e2e_final"),
                "sha256": sha256(args.out_dir / "bin" / "halo_video_e2e_final"),
            },
        },
        "scenes": scenes,
        "overall": overall,
        "gates": gates,
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (args.out_dir / "HC-CV24-FORMAL-VIDEO-R1.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "scene",
            "source_frames",
            "parent_inference_ms",
            "final_inference_ms",
            "inference_save_ms",
            "inference_speedup",
            "paired_inference_wins",
            "parent_total_ms",
            "final_total_ms",
            "complete_speedup",
            "parent_total_p95_ms",
            "final_total_p95_ms",
            "complete_p95_regression_percent",
            "parent_inference_cv_percent",
            "final_inference_cv_percent",
            "decoded_frames_identical",
            "all_complete",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scene in scenes:
            parent, final, comp = (
                scene["routes"]["parent"],
                scene["routes"]["final"],
                scene["comparison"],
            )
            writer.writerow(
                {
                    "scene": scene["scene"],
                    "source_frames": scene["source"]["source_frames"],
                    "parent_inference_ms": parent["inference_mean_ms"],
                    "final_inference_ms": final["inference_mean_ms"],
                    "inference_save_ms": comp["inference_save_ms"],
                    "inference_speedup": comp["inference_speedup"],
                    "paired_inference_wins": comp["paired_inference_wins"],
                    "parent_total_ms": parent["total_mean_ms"],
                    "final_total_ms": final["total_mean_ms"],
                    "complete_speedup": comp["complete_mean_speedup"],
                    "parent_total_p95_ms": parent["total_p95_ms"],
                    "final_total_p95_ms": final["total_p95_ms"],
                    "complete_p95_regression_percent": comp["complete_p95_regression_percent"],
                    "parent_inference_cv_percent": parent["inference_restart_cv_percent"],
                    "final_inference_cv_percent": final["inference_restart_cv_percent"],
                    "decoded_frames_identical": comp["decoded_rep1_frames_identical"],
                    "all_complete": parent["all_complete"] and final["all_complete"],
                }
            )

    lines = [
        "# HC-CV24 正式完整视频验证 R1",
        "",
        f"- status: `{report['status']}`",
        f"- decision: `{report['decision']}`",
        f"- selected: `{selected}`",
        f"- weighted inference save: `{overall['weighted_inference_save_ms']:.6f} ms`",
        f"- weighted inference speedup: `{overall['weighted_inference_speedup']:.6f}x`",
        "",
        "| Scene | Parent infer | Final infer | Save | Wins | Complete speedup | P95 regression |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in scenes:
        parent, final, comp = scene["routes"]["parent"], scene["routes"]["final"], scene["comparison"]
        lines.append(
            f"| {scene['scene']} | {parent['inference_mean_ms']:.6f} | "
            f"{final['inference_mean_ms']:.6f} | {comp['inference_save_ms']:.6f} | "
            f"{comp['paired_inference_wins']}/3 | {comp['complete_mean_speedup']:.6f}x | "
            f"{comp['complete_p95_regression_percent']:.3f}% |"
        )
    (args.out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "decision": report["decision"], "overall": overall, "gates": gates}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
