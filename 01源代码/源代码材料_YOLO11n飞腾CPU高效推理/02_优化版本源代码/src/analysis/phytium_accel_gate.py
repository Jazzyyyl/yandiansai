#!/usr/bin/env python3
"""Create a promotion gate for Phytium-specific acceleration routes.

This report is deliberately stricter than a library probe.  The probe answers
"is anything installed?".  This gate answers "what would be required before we
can honestly promote the route into the contest mainline?".
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def component_status(probe: dict[str, Any], key: str) -> dict[str, Any]:
    comp = probe.get("components", {}).get(key, {})
    link = probe.get("link_tests", {}).get(key, {})
    headers = comp.get("headers", []) or []
    libs = comp.get("libraries", []) or []
    pkg_hit = bool(comp.get("pkgconfig_hits"))
    ld_hit = bool(comp.get("ldconfig_hits"))
    link_status = link.get("status", "missing")
    usable = bool((libs or pkg_hit or ld_hit) and link_status == "passed")
    if usable:
        decision = "usable"
        reason = "headers/libraries found and minimal link test passed"
    elif headers and not (libs or pkg_hit or ld_hit):
        decision = "blocked_header_only"
        reason = "headers were found but no linkable libraries or loader/pkg-config hits were found"
    elif libs or pkg_hit or ld_hit:
        decision = "blocked_link_test"
        reason = f"candidate library evidence exists but link test status is {link_status}"
    else:
        decision = "blocked_unavailable"
        reason = "no usable headers/libraries/pkg-config/ldconfig evidence found"
    return {
        "decision": decision,
        "reason": reason,
        "headers": len(headers),
        "libraries": len(libs),
        "pkgconfig_hit": pkg_hit,
        "ldconfig_hit": ld_hit,
        "link_status": link_status,
    }


def ldd_has(probe: dict[str, Any], needles: list[str]) -> bool:
    text = probe.get("commands", {}).get("ldd_runner", {}).get("stdout", "").lower()
    return any(needle.lower() in text for needle in needles)


def gate_item(
    route: str,
    status: str,
    current_evidence: str,
    best_target: str,
    benchmark: list[str],
    promotion: list[str],
    decision: str,
) -> dict[str, Any]:
    return {
        "route": route,
        "status": status,
        "current_evidence": current_evidence,
        "best_target": best_target,
        "benchmark_plan": benchmark,
        "promotion_gate": promotion,
        "decision": decision,
    }


def build_report(probe: dict[str, Any]) -> dict[str, Any]:
    vml = component_status(probe, "vml_ft")
    vsipl = component_status(probe, "vsipl_ft")
    openamp = component_status(probe, "openamp")
    jailhouse = component_status(probe, "jailhouse")

    vml_linked = ldd_has(probe, ["vml", "phymath", "phy_math"])
    vsipl_linked = ldd_has(probe, ["vsip", "vsipl"])
    openamp_linked = ldd_has(probe, ["open_amp", "openamp", "metal", "rpmsg"])
    jailhouse_linked = ldd_has(probe, ["jailhouse"])

    items = [
        gate_item(
            "NEON Intrinsics",
            "partially_done",
            (
                "Real NEON NMS, preprocessing, and native-tail experiments exist. "
                "NMS and full-ROI preprocessing NEON are negative; anchor-block4 class scan is positive."
            ),
            "DFL/tail decode and fixed-size or tile-local preprocessing, not NMS",
            [
                "Keep anchor_block4 as default tail optimization evidence.",
                "Only revisit preprocessing with fixed-resolution/tile-local kernels.",
                "Use out0-vs-tail consistency and video E2E to reject tiny local-only wins.",
            ],
            [
                "Detection consistency: match ratio 1.0 or industrially acceptable near-1.0, class mismatch near 0.",
                "COCO subset/full mAP loss within the chosen gate.",
                "Video E2E speedup >= 2% for decode routes or >= 3% for preprocessing routes.",
            ],
            "continue_targeted",
        ),
        gate_item(
            "VML-FT vector math",
            vml["decision"],
            (
                f"Probe: headers={vml['headers']}, libs={vml['libraries']}, "
                f"pkg={vml['pkgconfig_hit']}, ldconfig={vml['ldconfig_hit']}, "
                f"link={vml['link_status']}, runner_linked={vml_linked}."
            ),
            "batched exp/sigmoid/softmax for DFL decode and class-logit scan",
            [
                "Run scripts/157_phytium_mathlib_microbench.sh as the standard math-library gate.",
                "Microbench std::exp / approximate exp / VML exp on batch sizes 16, 64, 256, 4096, 65536.",
                "Microbench sigmoid and DFL softmax expectation using the real tail tensor layout.",
                "If the vendor library uses nonstandard function names, pass PHYTIUM_VML_LIB, PHYTIUM_VML_EXP_SYMBOL, and PHYTIUM_VML_SIGMOID_SYMBOL.",
                "Integrate only through candidate-compact or anchor-block DFL paths to avoid tiny call overhead.",
            ],
            [
                "ldd or static build log proves VML-FT linkage.",
                "results/json/phytium_mathlib_microbench.json and docs/report/phytium_mathlib_microbench.md exist.",
                "Microbench >= 1.2x on realistic tail-vector sizes.",
                "Decode stage >= 1.3x or video E2E >= 1%-2%.",
                "COCO accuracy and tail consistency gates pass.",
            ],
            "blocked_until_library_available" if vml["decision"].startswith("blocked") else "probe_microbench_next",
        ),
        gate_item(
            "VSIPL-FT image/vector processing",
            vsipl["decision"],
            (
                f"Probe: headers={vsipl['headers']}, libs={vsipl['libraries']}, "
                f"pkg={vsipl['pkgconfig_hit']}, ldconfig={vsipl['ldconfig_hit']}, "
                f"link={vsipl['link_status']}, runner_linked={vsipl_linked}."
            ),
            "resize/color/normalize/layout preprocessing, compared against precompute_map_reuse_pad",
            [
                "Run scripts/158_phytium_preprocess_adapter_bench.sh as the standard VSIPL/preprocess adapter gate.",
                "Microbench 1280x720 -> 672 letterbox resize plus BGR/RGB and normalize.",
                "If the vendor library needs a wrapper, expose int fn(const unsigned char* bgr, int width, int height, int input_size, float* dst_chw).",
                "Pass PHYTIUM_VSIPL_PREPROCESS_LIB and PHYTIUM_VSIPL_PREPROCESS_SYMBOL to inject the wrapper.",
                "Check tensor diff against current scalar and current best precompute_map_reuse_pad.",
                "Measure video E2E, not only preprocessing microbench.",
            ],
            [
                "ldd or static build log proves VSIPL-FT linkage.",
                "results/json/phytium_preprocess_adapter_bench.json and docs/report/phytium_preprocess_adapter_bench.md exist.",
                "Tensor diff is exact or bounded and COCO subset gate passes.",
                "Preprocessing beats precompute_map_reuse_pad by >= 1.2x or saves >= 0.5 ms/frame.",
                "Video E2E improves >= 2%-3%.",
            ],
            "blocked_until_library_available" if vsipl["decision"].startswith("blocked") else "probe_microbench_next",
        ),
        gate_item(
            "OpenAMP / Jailhouse",
            "not_mainline_throughput_route",
            (
                f"Probe: openamp={openamp['decision']} link={openamp['link_status']} "
                f"runner_linked={openamp_linked}; jailhouse={jailhouse['decision']} "
                f"link={jailhouse['link_status']} runner_linked={jailhouse_linked}."
            ),
            "mixed-criticality real-time capture/control architecture, not raw YOLO FPS",
            [
                "Only design if a real-time camera/control task is added.",
                "Measure capture jitter, control-loop latency, inter-domain copy overhead, and AI FPS loss.",
                "Keep Linux NCNN inference in the main cell unless the task explicitly rewards isolation.",
            ],
            [
                "Clear real-time requirement exists.",
                "Kernel/device partition is stable and reproducible.",
                "Isolation does not reduce AI throughput below the final route target.",
                "Report claims determinism/isolation, not math acceleration.",
            ],
            "architecture_reserve_not_current_mainline",
        ),
    ]

    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "probe_source": probe.get("runner", ""),
        "native_linkage": {
            "vml_ft_linked": vml_linked,
            "vsipl_ft_linked": vsipl_linked,
            "openamp_linked": openamp_linked,
            "jailhouse_linked": jailhouse_linked,
        },
        "component_status": {
            "vml_ft": vml,
            "vsipl_ft": vsipl,
            "openamp": openamp,
            "jailhouse": jailhouse,
        },
        "gate_items": items,
        "mainline_recommendation": (
            "Promote only NEON/native-tail changes that pass E2E and accuracy gates. "
            "Keep VML-FT and VSIPL-FT behind install/link/microbench gates. "
            "Keep OpenAMP/Jailhouse as an optional real-time architecture extension."
        ),
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Phytium Acceleration Promotion Gate",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Summary",
        "",
        report["mainline_recommendation"],
        "",
        "## Native Linkage Check",
        "",
        "| Library/Route | Runner linked now |",
        "|---|---:|",
    ]
    for key, value in report["native_linkage"].items():
        lines.append(f"| {key} | {str(value).lower()} |")

    lines.extend(
        [
            "",
            "## Route Decisions",
            "",
            "| Route | Status | Best target | Decision |",
            "|---|---|---|---|",
        ]
    )
    for item in report["gate_items"]:
        lines.append(
            f"| {item['route']} | `{item['status']}` | {item['best_target']} | `{item['decision']}` |"
        )

    for item in report["gate_items"]:
        lines.extend(
            [
                "",
                f"## {item['route']}",
                "",
                f"Current evidence: {item['current_evidence']}",
                "",
                "Benchmark plan:",
            ]
        )
        lines.extend([f"- {x}" for x in item["benchmark_plan"]])
        lines.extend(["", "Promotion gate:"])
        lines.extend([f"- {x}" for x in item["promotion_gate"]])
        lines.extend(["", f"Decision: `{item['decision']}`"])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-json", default="results/json/phytium_library_probe.json")
    parser.add_argument("--json", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    probe = load_json(Path(args.probe_json))
    report = build_report(probe)

    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, Path(args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

