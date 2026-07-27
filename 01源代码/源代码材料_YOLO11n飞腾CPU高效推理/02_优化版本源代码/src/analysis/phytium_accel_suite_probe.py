#!/usr/bin/env python3
"""Probe and rank Phytium-provided acceleration libraries for this project."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any


COMPONENTS: list[dict[str, Any]] = [
    {
        "id": "arm_optimized_routines",
        "name": "ARM Optimized Routines",
        "class": "基础数学加速",
        "pipeline_stage": "DFL exp/sigmoid/fast-math",
        "homepage": "https://github.com/ARM-software/optimized-routines",
        "headers": [
            "*arm_optimized*.h",
            "mathlib.h",
            "v_math.h",
            "v_expf_inline.h",
            "*/optimized-routines/math/include/mathlib.h",
            "*/optimized-routines/math/aarch64/advsimd/v_math.h",
            "*/optimized-routines/math/aarch64/advsimd/v_expf_inline.h",
        ],
        "libraries": ["libmathlib*.so*", "libarmoptimized*.so*", "libarmpl_lp64*.so*", "libarmpl_ilp64*.so*"],
        "pkg_keywords": ["armpl", "mathlib"],
        "apt_packages": [],
        "fit": "conditional",
        "value": "可作为 VML-FT 不可用时的标量 libm/expf 替换候选，但必须重编译并证明 DFL 批量场景收益。",
        "risk": "不是 YOLO 推理框架；若只替换零散 expf，函数调用和小批量开销可能吞掉收益。",
        "gate": "构建 math 子项目，接入 phytium_mathlib_microbench，batch exp/sigmoid >= 1.2x 后才接 DFL。",
    },
    {
        "id": "openblas",
        "name": "OpenBLAS",
        "class": "线性代数底层加速",
        "pipeline_stage": "大矩阵 GEMM / Python 科学计算",
        "homepage": "https://github.com/OpenMathLib/OpenBLAS",
        "headers": ["cblas.h", "openblas_config.h"],
        "libraries": ["libopenblas*.so*", "libblas*.so*"],
        "pkg_keywords": ["openblas", "blas"],
        "apt_packages": ["libopenblas-dev", "libblas-dev"],
        "fit": "low_for_runtime",
        "value": "对离线分析、训练侧 numpy/scipy 可能有价值；对当前 NCNN 卷积主链路价值低。",
        "risk": "NCNN 已有自己的 ARM packing/conv kernel，强行 BLAS 化通常会增加 layout 转换和调度开销。",
        "gate": "只做离线 GEMM microbench；除非证明某个独立大矩阵环节占 E2E >5%，否则不进 runner。",
    },
    {
        "id": "lapack",
        "name": "LAPACK",
        "class": "线性代数高层求解",
        "pipeline_stage": "离线统计/校准",
        "homepage": "https://github.com/Reference-LAPACK/lapack",
        "headers": ["lapacke.h"],
        "libraries": ["liblapack*.so*"],
        "pkg_keywords": ["lapack"],
        "apt_packages": ["liblapack-dev", "liblapacke-dev"],
        "fit": "not_runtime",
        "value": "可用于离线分析或标定中的矩阵分解，不适合 YOLO 在线推理热路径。",
        "risk": "检测推理没有 SVD/特征值/方程组求解热区。",
        "gate": "不进入 native runner；仅在研究脚本需要高层线性代数时使用。",
    },
    {
        "id": "acl",
        "name": "Arm Compute Library",
        "class": "AI / 通用计算加速",
        "pipeline_stage": "替代推理后端或局部 tensor/image ops",
        "homepage": "https://github.com/ARM-software/ComputeLibrary",
        "headers": ["NEFunctions.h", "arm_compute*.h"],
        "libraries": ["libarm_compute*.so*"],
        "ignore_library_substrings": ["site-packages/torch.libs/"],
        "pkg_keywords": ["arm_compute", "compute"],
        "apt_packages": ["libarm-compute-dev"],
        "fit": "high_if_dev_package",
        "value": "理论上最值得深挖：提供 Arm NEON/OpenCL 机器学习算子，可作为 NCNN 对照后端或局部 conv/activation/preprocess 实验。",
        "risk": "当前系统没有开发头文件；Python wheel 私有 libarm_compute 不适合直接链接。迁移 YOLO 全图成本高。",
        "gate": "获得官方 22.02/飞腾包后，先跑 1-3 个 Conv/SiLU/resize microbench，再决定是否做 ArmNN/ACL 后端对照。",
    },
    {
        "id": "armnn",
        "name": "ArmNN",
        "class": "AI 推理框架",
        "pipeline_stage": "替代推理框架",
        "homepage": "https://github.com/ARM-software/armnn",
        "headers": ["ArmNN.hpp"],
        "libraries": ["libarmnn*.so*"],
        "pkg_keywords": ["armnn"],
        "apt_packages": ["libarmnn-dev"],
        "fit": "medium_if_package",
        "value": "可作为 ONNX/TFLite 端侧推理对照框架，评估 ACL 后端是否优于 NCNN。",
        "risk": "项目官方状态偏 legacy；ONNX 算子覆盖和 YOLO 后处理仍需自建，迁移风险大。",
        "gate": "只在 ACL 可用后做 YOLO11n ONNX/TFLite smoke；若 COCO500 和 tensor E2E 同时过门槛才扩大。",
    },
    {
        "id": "ne10",
        "name": "Ne10",
        "class": "轻量化 DSP / 图像加速",
        "pipeline_stage": "预处理向量/图像小算子",
        "homepage": "https://github.com/projectNe10/Ne10",
        "headers": ["NE10.h", "Ne10.h", "*/ne10/NE10.h", "*/ne10/Ne10.h"],
        "libraries": ["libNE10*.so*", "libne10*.so*"],
        "pkg_keywords": ["ne10"],
        "apt_packages": ["libne10-dev"],
        "fit": "medium_for_preprocess",
        "value": "比 BLAS/FFT 更贴近预处理，可尝试 vector normalize / color transform / resize 片段。",
        "risk": "库较老，API 未必覆盖 BGR->letterbox->normalize->CHW 融合；拆成多次调用会增加搬运。",
        "gate": "安装 libne10-dev 后，只比较完整 preprocess adapter，必须胜过 precompute_map_reuse_pad >=1.2x。",
    },
    {
        "id": "fftw",
        "name": "FFTW",
        "class": "傅里叶计算",
        "pipeline_stage": "无在线热路径",
        "homepage": "https://www.fftw.org/",
        "headers": ["fftw3.h"],
        "libraries": ["libfftw3*.so*"],
        "pkg_keywords": ["fftw"],
        "apt_packages": ["libfftw3-dev"],
        "fit": "not_runtime",
        "value": "信号/频域任务很强，但当前 YOLO 检测链路没有 FFT 热区。",
        "risk": "引入后无法解释对目标检测推理吞吐的直接收益。",
        "gate": "不进入主线；仅保留为非本赛题方向的负选择说明。",
    },
    {
        "id": "benchfft",
        "name": "benchFFT",
        "class": "FFT 性能基准测试",
        "pipeline_stage": "FFT 库评测工具",
        "homepage": "https://fftw.org/benchfft/",
        "headers": [],
        "libraries": [],
        "executables": ["benchfft"],
        "pkg_keywords": ["benchfft"],
        "apt_packages": [],
        "fit": "not_runtime",
        "value": "只用于 FFT 实现性能比较，不加速 YOLO。",
        "risk": "与当前推理链路无关。",
        "gate": "不投入。",
    },
    {
        "id": "jvsip",
        "name": "jvsip",
        "class": "VSIPL 标准信号处理",
        "pipeline_stage": "向量/信号处理候选",
        "homepage": "https://github.com/rrjudd/jvsip",
        "headers": ["vsip.h"],
        "libraries": ["libvsip*.so*", "libjvsip*.so*"],
        "pkg_keywords": ["vsip", "jvsip"],
        "apt_packages": [],
        "fit": "low_for_runtime",
        "value": "可作为 VSIPL 标准接口参考，但不是飞腾专用加速闭环本身。",
        "risk": "参考实现更偏可移植性；若没有飞腾优化版，性能未必优于手写 NEON/NCNN。",
        "gate": "只有拿到飞腾 VSIPL 优化版时才做 preprocess adapter gate。",
    },
    {
        "id": "tasp_vsipl_core_plus",
        "name": "tasp-vsipl-core-plus",
        "class": "VSIPL 标准信号处理",
        "pipeline_stage": "向量/图像处理候选",
        "homepage": "http://www.vsipl.org/",
        "headers": ["vsip.hpp", "vsip/*.hpp", "vsip.h"],
        "libraries": ["libvsip*.so*", "libvsipl*.so*", "libtasp*.so*"],
        "pkg_keywords": ["vsip", "vsipl", "tasp"],
        "apt_packages": [],
        "fit": "conditional",
        "value": "若飞腾提供优化版，最适合接预处理 adapter，目标是 resize/normalize/channel transform。",
        "risk": "当前机器没有 VSIPL 头文件/库；标准接口未必直接覆盖 letterbox+CHW fused layout。",
        "gate": "沿用 PHYTIUM_VSIPL_PREPROCESS_LIB adapter，完整 tensor diff + E2E >=2%-3%。",
    },
    {
        "id": "ffmpeg",
        "name": "FFmpeg",
        "class": "多媒体音视频处理",
        "pipeline_stage": "视频 decode/encode/color-scale",
        "homepage": "https://github.com/FFmpeg/FFmpeg",
        "headers": [
            "*/libavcodec/avcodec.h",
            "*/libavformat/avformat.h",
            "*/libavutil/avutil.h",
            "*/libswscale/swscale.h",
        ],
        "libraries": ["libavcodec*.so*", "libavformat*.so*", "libavutil*.so*", "libswscale*.so*"],
        "pkg_keywords": ["libavcodec", "libavformat", "libavutil", "libswscale", "ffmpeg"],
        "apt_packages": ["libavcodec-dev", "libavformat-dev", "libavutil-dev", "libswscale-dev"],
        "fit": "high_for_video_io",
        "value": "当前系统已有 ffmpeg 命令和 runtime libs；可减少 C++ video runner 里管道 I/O、解码/编码、色彩转换开销。",
        "risk": "它不直接提升 COCO tensor E2E；若作为主创新容易偏离 AI 核心计算。缺 dev headers 时不能直接编译链接。",
        "gate": "安装 dev 包后做 libavcodec/libswscale runner，对比现有 ffmpeg pipe video E2E，提升 >=5% 才纳入演示链路。",
    },
]


def run(cmd: list[str], timeout: int = 12) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError as exc:
        return {"cmd": cmd, "returncode": 127, "stdout": "", "stderr": str(exc)}
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "returncode": 124,
            "stdout": (exc.stdout or "").strip() if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "").strip() if isinstance(exc.stderr, str) else "timeout",
        }


def parse_roots(values: list[str] | None) -> list[Path]:
    roots: list[Path] = []
    defaults = ["/usr", "/usr/local", "/opt", "/lib", "/home/thtf/opt", "/home/thtf"]
    for raw in defaults + list(values or []):
        path = Path(raw).expanduser()
        if path.exists() and path not in roots:
            roots.append(path)
    return roots


def build_find_expr(patterns: list[str]) -> list[str]:
    expr: list[str] = []
    for pat in patterns:
        if expr:
            expr.append("-o")
        if "/" in pat:
            expr.extend(["-ipath", pat])
        else:
            expr.extend(["-iname", pat])
    return expr


def find_paths(patterns: list[str], roots: list[Path], max_results: int = 120) -> list[str]:
    if not patterns:
        return []
    expr = build_find_expr(patterns)
    results: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        found = run(["find", str(root), "-xdev", "(", *expr, ")", "-print"], timeout=10)
        if found["returncode"] not in (0, 1):
            continue
        for line in found["stdout"].splitlines():
            if not line:
                continue
            lower = line.lower()
            if "/__pycache__/" in lower or lower.endswith(".pyc"):
                continue
            if line not in results:
                results.append(line)
                if len(results) >= max_results:
                    return results
    return results


def grep_lines(text: str, keywords: list[str]) -> list[str]:
    hits: list[str] = []
    for line in text.splitlines():
        lower = line.lower()
        if any(k.lower() in lower for k in keywords):
            if line not in hits:
                hits.append(line)
    return hits


def filter_ignored(paths: list[str], ignored_substrings: list[str]) -> list[str]:
    if not ignored_substrings:
        return paths
    lowered = [token.lower() for token in ignored_substrings]
    return [path for path in paths if not any(token in path.lower() for token in lowered)]


def apt_policy(package: str) -> dict[str, str]:
    result = run(["apt-cache", "policy", package], timeout=8)
    installed = ""
    candidate = ""
    for line in result["stdout"].splitlines():
        stripped = line.strip()
        if stripped.startswith("已安装") or stripped.lower().startswith("installed"):
            installed = re.split(r"[:：]", stripped, maxsplit=1)[-1].strip()
        elif stripped.startswith("候选") or stripped.lower().startswith("candidate"):
            candidate = re.split(r"[:：]", stripped, maxsplit=1)[-1].strip()
    return {"package": package, "installed": installed, "candidate": candidate, "raw": result["stdout"]}


def summarize_availability(item: dict[str, Any]) -> str:
    header_count = len(item["headers_found"])
    lib_count = len(item["libraries_found"]) + len(item["ldconfig_hits"])
    pkg_count = len(item["pkg_config_hits"])
    exe_count = len(item.get("executables_found", []))
    dev_installed = any(p.get("installed") and p.get("installed") not in {"(无)", "(none)", "none"} for p in item["apt_policy"])
    if header_count and lib_count:
        return "dev_linkable_candidate"
    if header_count:
        return "headers_only"
    if lib_count or exe_count:
        return "runtime_only"
    if pkg_count or dev_installed:
        return "package_installed"
    if any(p.get("candidate") and p.get("candidate") not in {"(无)", "(none)", "none"} for p in item["apt_policy"]):
        return "installable_not_installed"
    return "not_found"


def recommendation(item: dict[str, Any]) -> str:
    comp = item["component"]
    avail = item["availability"]
    fit = comp["fit"]
    if comp["id"] in {"acl", "ffmpeg", "ne10", "tasp_vsipl_core_plus", "arm_optimized_routines"}:
        if avail == "dev_linkable_candidate":
            return "run_microbench_gate_now"
        if avail in {"headers_only", "runtime_only", "installable_not_installed", "not_found"}:
            return "prepare_install_or_build_then_gate"
    if fit in {"not_runtime", "low_for_runtime"}:
        return "document_negative_or_offline_only"
    return "defer_until_package_available"


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines: list[str] = [
        "# Phytium Acceleration Library Applicability",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Executive Decision",
        "",
        "The current YOLO/NCNN contest pipeline should prioritize libraries that can",
        "enter one of the measured hot paths: preprocessing, NCNN/tensor inference,",
        "DFL/decode/NMS, or video I/O. Libraries that only accelerate generic linear",
        "algebra, FFT, or offline numerical analysis should not be promoted as online",
        "AI inference optimizations unless a measured hot path is found.",
        "",
        "Recommended priority:",
        "",
        "1. Arm Compute Library: highest technical upside if official dev package is available; test as an ACL/ArmNN backend or local Conv/activation/preprocess microbench.",
        "2. FFmpeg dev libraries: useful for video-demo E2E and removing pipe overhead, but not a COCO tensor inference innovation.",
        "3. Ne10 or VSIPL optimized implementation: only for a complete preprocess adapter, not fragmented vector calls.",
        "4. ARM Optimized Routines: possible fallback for DFL exp/sigmoid if VML-FT is unavailable, but must beat the existing scalar math gate.",
        "5. OpenBLAS/LAPACK/FFTW/benchFFT/jvsip reference code: document as low-fit or offline-only for this YOLO path.",
        "",
        "## Remote Availability Matrix",
        "",
        "| Library | Stage | Fit | Availability | Headers | Libraries/ldconfig | Dev candidate | Recommendation |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for item in report["items"]:
        comp = item["component"]
        dev_candidates = [
            p["package"] + "=" + (p.get("candidate") or "-")
            for p in item["apt_policy"]
            if p.get("candidate") and p.get("candidate") not in {"(无)", "(none)", "none"}
        ]
        lines.append(
            f"| {comp['name']} | {comp['pipeline_stage']} | {comp['fit']} | {item['availability']} | "
            f"{len(item['headers_found'])} | {len(item['libraries_found']) + len(item['ldconfig_hits'])} | "
            f"{', '.join(dev_candidates[:3]) if dev_candidates else '-'} | {item['recommendation']} |"
        )
    lines.extend(
        [
            "",
            "## Applicability By Library",
            "",
        ]
    )
    for item in report["items"]:
        comp = item["component"]
        lines.extend(
            [
                f"### {comp['name']}",
                "",
                f"- Function class: {comp['class']}",
                f"- Pipeline stage: {comp['pipeline_stage']}",
                f"- Homepage: {comp['homepage']}",
                f"- Availability: `{item['availability']}`",
                f"- Project fit: `{comp['fit']}`",
                f"- Value: {comp['value']}",
                f"- Risk: {comp['risk']}",
                f"- Gate: {comp['gate']}",
                f"- Recommendation: `{item['recommendation']}`",
                "",
                "Evidence:",
                "",
                f"- headers: {json.dumps(item['headers_found'][:8], ensure_ascii=False)}",
                f"- libraries: {json.dumps(item['libraries_found'][:8], ensure_ascii=False)}",
                f"- ldconfig: {json.dumps(item['ldconfig_hits'][:8], ensure_ascii=False)}",
                f"- pkg-config: {json.dumps(item['pkg_config_hits'][:8], ensure_ascii=False)}",
                f"- executables: {json.dumps(item.get('executables_found', []), ensure_ascii=False)}",
                "",
            ]
        )
    lines.extend(
        [
            "## Next Experiments",
            "",
            "| Priority | Experiment | Why | Gate |",
            "|---:|---|---|---|",
            "| 1 | Install/build ACL dev package and run Conv/SiLU/preprocess microbench | Only listed library with direct ML primitive coverage | isolated op >=1.2x and native tensor E2E positive before COCO gate |",
            "| 2 | Install FFmpeg dev headers and replace pipe video loop with libavcodec/libswscale runner | Current full-video C++ path is affected by I/O and pipe overhead | video E2E >=5% vs current pipe runner; do not use as mAP evidence |",
            "| 3 | Install Ne10 or optimized VSIPL and implement complete preprocess adapter | Preprocess is a measured fixed per-frame cost | beats precompute_map_reuse_pad by >=1.2x or saves >=0.5 ms/frame |",
            "| 4 | Build ARM Optimized Routines math subproject and compare expf/sigmoid | VML-FT is unavailable; DFL softmax still uses scalar exp | batch exp/sigmoid >=1.2x, then DFL decode >=1% |",
            "| 5 | Keep OpenBLAS/LAPACK/FFTW as offline-only | Not in the online YOLO hot path | no runner integration unless profiling proves a hot path |",
            "",
            "## Current Runner Linkage",
            "",
            "```text",
            report["commands"].get("ldd_runner", {}).get("stdout", ""),
            "```",
            "",
            "## System Evidence",
            "",
            "```text",
            report["commands"].get("uname", {}).get("stdout", ""),
            report["commands"].get("ffmpeg_version", {}).get("stdout", ""),
            "```",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_video_e2e")
    parser.add_argument("--extra-root", action="append", default=[])
    parser.add_argument("--json", default="results/json/phytium_accel_suite_probe.json")
    parser.add_argument("--md", default="docs/report/phytium_accel_suite_applicability.md")
    args = parser.parse_args()

    roots = parse_roots(args.extra_root)
    pkg_all = run(["pkg-config", "--list-all"], timeout=10) if shutil.which("pkg-config") else {"stdout": ""}
    ldconfig = run(["ldconfig", "-p"], timeout=10) if shutil.which("ldconfig") else {"stdout": ""}

    items: list[dict[str, Any]] = []
    for comp in COMPONENTS:
        headers_found = find_paths(comp.get("headers", []), roots)
        libraries_found = filter_ignored(
            find_paths(comp.get("libraries", []), roots),
            comp.get("ignore_library_substrings", []),
        )
        executables_found = [shutil.which(exe) for exe in comp.get("executables", []) if shutil.which(exe)]
        pkg_hits = grep_lines(pkg_all.get("stdout", ""), comp.get("pkg_keywords", []))
        ld_hits = grep_lines(ldconfig.get("stdout", ""), comp.get("pkg_keywords", []))
        apt = [apt_policy(pkg) for pkg in comp.get("apt_packages", []) if shutil.which("apt-cache")]
        item = {
            "component": comp,
            "headers_found": headers_found,
            "libraries_found": libraries_found,
            "executables_found": executables_found,
            "pkg_config_hits": pkg_hits,
            "ldconfig_hits": ld_hits,
            "apt_policy": apt,
        }
        item["availability"] = summarize_availability(item)
        item["recommendation"] = recommendation(item)
        items.append(item)

    report = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "search_roots": [str(p) for p in roots],
        "items": items,
        "commands": {
            "uname": run(["uname", "-a"], timeout=5),
            "ldd_runner": run(["ldd", args.runner], timeout=8) if Path(args.runner).exists() else {"stdout": "runner missing"},
            "ffmpeg_version": run(["ffmpeg", "-version"], timeout=8) if shutil.which("ffmpeg") else {"stdout": "ffmpeg missing"},
        },
    }

    out_json = Path(args.json)
    out_md = Path(args.md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, out_md)
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

