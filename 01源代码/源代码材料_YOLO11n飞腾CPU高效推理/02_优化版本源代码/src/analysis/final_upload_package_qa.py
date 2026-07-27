from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
FINAL_UPLOAD = ROOT / "dist" / "final_upload"
ZIP_PATH = FINAL_UPLOAD / "submission_package_yolo11n_phytium_cpu.zip"
OUT_JSON = ROOT / "results" / "json" / "final_upload_package_qa.json"
OUT_MD = ROOT / "docs" / "submission" / "20_final_upload_package_qa.md"
OUT_FINAL_MD = FINAL_UPLOAD / "FINAL_UPLOAD_PACKAGE_QA.md"

REQUIRED_UPLOAD_FILES = [
    "赛题三_技术报告_YOLO11n飞腾CPU高效推理.pdf",
    "赛题三_技术报告_YOLO11n飞腾CPU高效推理.docx",
    "赛题三_演示PPT_YOLO11n飞腾CPU高效推理.pptx",
    "demo_video_narrated_yolo11n_phytium_cpu.mp4",
    "submission_package_yolo11n_phytium_cpu.zip",
    "FINAL_UPLOAD_MANIFEST.md",
    "FINAL_UPLOAD_PACKAGE_QA.md",
    "JUDGE_SCORE_ATTACK_MAP.md",
    "REHEARSAL_EXECUTION_CARD.md",
]

REQUIRED_ZIP_FILES = [
    "docs/submission/final/赛题三_技术报告_YOLO11n飞腾CPU高效推理.docx",
    "docs/submission/final/赛题三_技术报告_YOLO11n飞腾CPU高效推理.pdf",
    "docs/submission/final/赛题三_演示PPT_YOLO11n飞腾CPU高效推理.pptx",
    "docs/submission/iteration_reviews/iteration_13_judge_review.md",
    "scripts/76_run_live_demo_rehearsal_orchestrator.ps1",
    "results/json/final_evidence_package.json",
]

FORBIDDEN_PATTERNS = [
    "历史候选模型",
    "legacy_model",
    "非主线候选",
    "legacy_model",
    "project_venv",
    "@qwer",
    "besti622",
    "提交包补齐前",
    "缺少可选模型",
    "非主线模型",
    "DOCX 页面级视觉渲染未完成",
    "缺少 LibreOffice",
    "Word COM 导出超时",
    "未完成页面级",
    "-Port 28601",
    "-User thtf",
    "密码：",
    "密码=",
]

TEXT_SUFFIXES = {
    ".md",
    ".txt",
    ".json",
    ".csv",
    ".py",
    ".mjs",
    ".ps1",
    ".sh",
    ".xml",
}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def scan_text_file(path: Path) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return hits
    for pattern in FORBIDDEN_PATTERNS:
        if pattern in text:
            hits.append({"file": str(path), "pattern": pattern})
    return hits


def scan_zip(zip_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    names: list[str] = []
    hits: list[dict[str, str]] = []
    if not zip_path.exists():
        return names, hits
    with zipfile.ZipFile(zip_path) as zf:
        names = [name for name in zf.namelist() if not name.endswith("/")]
        for name in names:
            suffix = Path(name).suffix.lower()
            if suffix not in TEXT_SUFFIXES:
                continue
            try:
                text = zf.read(name).decode("utf-8", errors="ignore")
            except Exception:
                continue
            for pattern in FORBIDDEN_PATTERNS:
                if pattern in text:
                    hits.append({"file": f"zip:{name}", "pattern": pattern})
    return names, hits


def main() -> None:
    generated_at = datetime.now().isoformat(timespec="seconds")
    FINAL_UPLOAD.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)

    upload_files = []
    for path in sorted(FINAL_UPLOAD.iterdir(), key=lambda p: p.name):
        if path.is_file():
            upload_files.append(
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "updated_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )

    missing_upload_files = [name for name in REQUIRED_UPLOAD_FILES if not (FINAL_UPLOAD / name).exists()]
    final_hits: list[dict[str, str]] = []
    for path in FINAL_UPLOAD.rglob("*"):
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            final_hits.extend(scan_text_file(path))

    zip_names, zip_hits = scan_zip(ZIP_PATH)
    missing_required_extract_files = [name for name in REQUIRED_ZIP_FILES if name not in set(zip_names)]
    stage_dir = ROOT / "dist" / "submission_source_package"
    stage_unique_file_count = sum(1 for p in stage_dir.rglob("*") if p.is_file()) if stage_dir.exists() else 0

    rehearsal_json = ROOT / "results" / "json" / "live_demo_rehearsal_audit.json"
    rehearsal_md = ROOT / "docs" / "submission" / "17_live_demo_rehearsal_audit.md"
    ssh_probe = read_json(ROOT / "results" / "json" / "sunlogin_ssh_tunnel_probe.json")
    orchestrator = read_json(ROOT / "results" / "json" / "live_demo_rehearsal_orchestrator.json")

    hits = final_hits + zip_hits
    status = "pass" if not missing_upload_files and not missing_required_extract_files and not hits else "fail"
    result: dict[str, Any] = {
        "generated_at": generated_at,
        "status": status,
        "overall_goal_status": "rehearsal_pending",
        "final_upload_dir": str(FINAL_UPLOAD),
        "final_upload_files": upload_files,
        "missing_upload_files": missing_upload_files,
        "source_zip": {
            "path": str(ZIP_PATH),
            "bytes": ZIP_PATH.stat().st_size if ZIP_PATH.exists() else 0,
            "stage_unique_file_count": stage_unique_file_count,
            "extract_unique_file_count": len(set(zip_names)),
            "manifest_missing_count": len(missing_required_extract_files),
            "missing_required_extract_files": missing_required_extract_files,
        },
        "text_scan_status": "pass" if not hits else "fail",
        "text_scan_hit_count": len(hits),
        "text_scan_hits": hits[:50],
        "ssh_tunnel_probe": ssh_probe,
        "rehearsal_orchestrator": orchestrator,
        "live_rehearsal_evidence": {
            "json_exists": rehearsal_json.exists(),
            "md_exists": rehearsal_md.exists(),
            "required_for_goal_completion": True,
        },
    }

    lines = [
        "# 最终上传包 QA 报告",
        "",
        f"生成时间：`{generated_at}`",
        "",
        "## 1. 结论",
        "",
        "| 项目 | 结果 |",
        "|---|---|",
        f"| 最终上传目录 | {'通过' if not missing_upload_files else '失败'} |",
        f"| 源码包关键条目 | {'通过' if not missing_required_extract_files else '失败'} |",
        f"| 包内/目录文本扫描 | {'通过' if not hits else '失败'} |",
        f"| SSH 隧道预检 | {ssh_probe.get('status', 'missing')} |",
        f"| 彩排总控 dry run | {orchestrator.get('status', 'missing')} |",
        "| 总目标完成状态 | 实机彩排待完成 |",
        "",
        "本 QA 证明最终上传文件和源码包结构已齐；但赛题总目标仍需要飞腾实机彩排审计 `pass` 后才能严格标记完成。",
        "",
        "## 2. 最终上传目录文件",
        "",
        "| 文件 | 字节数 | 更新时间 |",
        "|---|---:|---|",
    ]
    lines += [f"| `{row['name']}` | {row['bytes']} | {row['updated_at']} |" for row in upload_files]
    lines += [
        "",
        "## 3. 源码包 QA",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        f"| zip 大小 | {result['source_zip']['bytes']} |",
        f"| staged 唯一文件数 | {stage_unique_file_count} |",
        f"| zip 唯一文件数 | {len(set(zip_names))} |",
        f"| required missing | {len(missing_required_extract_files)} |",
        f"| text scan hits | {len(hits)} |",
        "",
        "## 4. 剩余硬门槛",
        "",
        "| 证据 | 状态 |",
        "|---|---|",
        f"| `results/json/live_demo_rehearsal_audit.json` | {'存在' if rehearsal_json.exists() else '缺失'} |",
        f"| `docs/submission/17_live_demo_rehearsal_audit.md` | {'存在' if rehearsal_md.exists() else '缺失'} |",
        "",
        "下一步：运行 `scripts/76_run_live_demo_rehearsal_orchestrator.ps1 -Prompt`，交互式完成 SSH 登录和彩排回收。",
        "",
    ]

    text = "\n".join(lines)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(text, encoding="utf-8")
    OUT_FINAL_MD.write_text(text, encoding="utf-8")
    print(f"FINAL_UPLOAD_PACKAGE_QA status={status} json={rel(OUT_JSON)} md={rel(OUT_MD)}")


if __name__ == "__main__":
    main()

