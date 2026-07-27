"""Audit a live demo rehearsal summary and optional log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Phytium live demo rehearsal output")
    parser.add_argument("--summary", default="results/json/live_demo_rehearsal_summary.json")
    parser.add_argument("--log", default="")
    parser.add_argument("--out-json", default="results/json/live_demo_rehearsal_audit.json")
    parser.add_argument("--out-md", default="docs/submission/17_live_demo_rehearsal_audit.md")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    if not summary_path.exists():
        raise FileNotFoundError(f"summary not found: {summary_path}")
    summary = load_json(summary_path)

    artifacts = summary.get("artifacts", [])
    missing = [item for item in artifacts if not item.get("exists")]
    arch = str(summary.get("architecture") or summary.get("machine") or "")
    cpu_model = str(summary.get("cpu_model") or "")
    arch_ok = "aarch64" in arch.lower() or "arm64" in arch.lower()
    cpu_ok = any(token in cpu_model.lower() for token in ("phytium", "ft-", "d3000", "d2000", "腾"))
    artifact_ok = not missing and bool(artifacts)

    log_path = Path(args.log) if args.log else None
    log_exists = bool(log_path and log_path.exists())
    log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_exists else ""
    log_has_platform = ("Architecture:" in log_text or "ARCH=" in log_text) and (
        "Phytium" in log_text or "CPU_MODEL=" in log_text or "aarch64" in log_text
    )

    status = "pass" if arch_ok and artifact_ok and (log_exists is False or log_has_platform) else "partial"
    audit = {
        "status": status,
        "summary": str(summary_path),
        "log": str(log_path) if log_path else "",
        "arch": arch,
        "cpu_model": cpu_model,
        "arch_ok": arch_ok,
        "cpu_ok": cpu_ok,
        "artifact_ok": artifact_ok,
        "missing_artifacts": missing,
        "log_exists": log_exists,
        "log_has_platform": log_has_platform,
        "run_short_gate": summary.get("run_short_gate", "0"),
        "max_frames": summary.get("max_frames", ""),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [
        ("平台架构", arch, "通过" if arch_ok else "待确认"),
        ("CPU 型号", cpu_model or "未记录", "通过" if cpu_ok else "待确认"),
        ("关键文件", f"{len(artifacts) - len(missing)}/{len(artifacts)} present", "通过" if artifact_ok else "缺失"),
        ("日志文件", str(log_path) if log_path else "未提供", "通过" if not log_path or log_has_platform else "待确认"),
        ("短 gate", str(summary.get("run_short_gate", "0")), "记录"),
    ]
    md = [
        "# 现场演示彩排审计",
        "",
        f"结论：`{status}`",
        "",
        "| 检查项 | 证据 | 判定 |",
        "|---|---|---|",
    ]
    for name, evidence, verdict in rows:
        md.append(f"| {name} | `{evidence}` | {verdict} |")
    md += [
        "",
        "## 缺失文件",
        "",
    ]
    if missing:
        md += ["| 文件 |", "|---|"]
        md += [f"| `{item.get('path')}` |" for item in missing]
    else:
        md.append("无。")
    md += [
        "",
        "## 现场说明",
        "",
        "- `pass` 表示短彩排已证明平台信息与关键交付文件存在。",
        "- 若未运行短 gate，现场仍可用已生成 JSON/CSV/视频证据说明 full COCO 与长耗时实验结果。",
        "- 该审计不替代最终答辩演示，只用于赛前确认远程环境和证据链可用。",
    ]
    write_text(Path(args.out_md), "\n".join(md) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

