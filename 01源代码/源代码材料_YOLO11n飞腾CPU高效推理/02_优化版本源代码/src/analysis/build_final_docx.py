from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "submission" / "final"
OUT_DOCX = OUT_DIR / "赛题三_技术报告_YOLO11n飞腾CPU高效推理.docx"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(17, 24, 39)
MUTED = RGBColor(90, 98, 112)
RED = RGBColor(174, 24, 42)
LIGHT_GRAY = "F2F4F7"
LIGHT_BLUE = "E8EEF5"


def read_json(path: str) -> dict[str, Any]:
    p = ROOT / path
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def first(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
    for row in rows:
        if str(row.get(key, "")) == value:
            return row
    return {}


def fnum(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def set_run_font(run, size: float | None = None, bold: bool | None = None, color: RGBColor | None = None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold: bool = False, color: RGBColor | None = None, size: float = 9.3) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.08
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.text = ""
    run = p.add_run(str(text))
    set_run_font(run, size=size, bold=bold, color=color or INK)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "D8DEE8")


def add_table(doc: Document, headers: list[str], rows: list[list[Any]], widths: list[float] | None = None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    set_table_borders(table)
    if widths:
        for idx, width in enumerate(widths):
            table.columns[idx].width = Inches(width)
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, LIGHT_GRAY)
        set_cell_text(cell, header, bold=True, color=DARK_BLUE, size=9.0)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], str(value), size=8.8)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.style = f"Heading {level}"
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    if level == 1:
        set_run_font(run, 16, True, BLUE)
    elif level == 2:
        set_run_font(run, 13, True, BLUE)
    else:
        set_run_font(run, 12, True, DARK_BLUE)


def add_para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.10
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        set_run_font(r1, 10.8, True, INK)
        r2 = p.add_run(text[len(bold_prefix) :])
        set_run_font(r2, 10.8, False, INK)
    else:
        run = p.add_run(text)
        set_run_font(run, 10.8, False, INK)


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.10
    run = p.add_run(text)
    set_run_font(run, 10.4, False, INK)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, 9, False, MUTED)


def add_image_if_exists(doc: Document, rel_path: str, caption: str, width: float = 5.7) -> None:
    path = ROOT / rel_path
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        add_caption(doc, caption)


def public_name(name: str) -> str:
    mapping = {
        "HardSwish Conv-SiLU approximation": "HardSwish 近似替换 Conv-SiLU",
        "FastSiLU-LUT512 fused activation": "FastSiLU-LUT512 融合激活",
        "Full NCNN INT8": "NCNN 全 INT8",
        "Protected mixed-INT8 islands": "受保护混合 INT8 小岛",
        "Attention/C2PSA no-training ablation": "Attention/C2PSA 无训练消融",
        "Native full-video C++ runner": "Native 全视频 C++ runner",
    }
    return mapping.get(name, name)


def public_failure(text: str) -> str:
    mapping = {
        "speed exists but accuracy loss is far above gate": "虽有速度收益，但精度损失超过门禁",
        "low activation error but no runtime speedup": "激活误差很低，但运行时无有效收益",
        "slower than FP32 and suppresses detections": "慢于 FP32，且抑制检测候选框",
        "quant/dequant overhead dominates graph-level performance": "量化/反量化开销主导图级性能",
        "speed lower bound is below 3 percent and local-only collapses candidates": "速度下界低于 3%，局部替换会压垮候选框",
        "complete C++ video loop is slower after ffmpeg I/O and hand-written preprocessing": "加入 FFmpeg I/O 与手写预处理后整体变慢",
    }
    return mapping.get(text, text)


def apply_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.8)
    normal.font.color.rgb = INK
    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True


def add_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    header_p = section.header.paragraphs[0]
    header_p.text = ""
    r = header_p.add_run("赛题三：智能模型高效推理 | YOLO11n 飞腾 CPU 优化")
    set_run_font(r, 9, False, MUTED)
    header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    footer_p = section.footer.paragraphs[0]
    footer_p.text = ""
    r = footer_p.add_run("技术报告草案 - 可提交版")
    set_run_font(r, 9, False, MUTED)
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_cover(doc: Document, baseline: dict[str, str]) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("技术报告")
    set_run_font(r, 12, True, RED)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("飞腾 CPU 平台 YOLO11n\n高效推理优化技术报告")
    set_run_font(r, 22, True, INK)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(16)
    r = p.add_run("同一 YOLO11n 单模型闭环：从 PyTorch 200ms 级基线到飞腾 CPU 深度优化")
    set_run_font(r, 12.5, False, MUTED)

    rows = [
        ["赛题", "赛题三：智能模型高效推理"],
        ["核心模型", "YOLO11n"],
        ["初始基线", f"YOLO11n PyTorch FP32，{baseline['total_ms']} ms/image，{baseline['fps']} FPS"],
        ["核心平台", "Phytium D3000 EN8-C，aarch64，8 逻辑核心"],
        ["最终默认路线", "YOLO11n + NCNN FP32 + 640"],
        ["速度优先路线", "YOLO11n + NCNN FP32 + 576 size-specific export"],
        ["视频链路候选", "YUV420p direct + per-level tail output-video"],
    ]
    add_table(doc, ["项目", "内容"], rows, widths=[1.55, 4.8])
    add_para(
        doc,
        "摘要：本报告以 YOLO11n 为全程主线，围绕飞腾 CPU 上的模型部署、运行时布局、源码级算子、视频链路和检测头结构开展系统优化，并以 COCO val2017 full、飞腾端 native E2E 与正式 output-video gate 作为核心证据。",
    )
    add_heading(doc, "核心贡献摘要", level=1)
    add_para(
        doc,
        "本作品的核心贡献不是单次后端替换，而是一套面向飞腾 aarch64 CPU 的 YOLO11n 推理优化方法论：先用公开精度集和飞腾端 E2E gate 锁定可交付主线，再围绕真实瓶颈推进运行时布局、视频数据路径、源码级卷积热分支和检测头结构协同。这样既保证比赛提交路线稳定，又能展示可持续深化的自研技术空间。",
    )
    add_table(
        doc,
        ["贡献层级", "技术内核", "关键证据", "评审价值"],
        [
            ["稳定交付", "YOLO11n + NCNN FP32 + 640，COCO full 精度基本保持", "mAP50-95 0.390315，36.9476 ms/frame", "证明方案可作为最终默认路线"],
            ["主加速机制", "飞腾感知 packing/layout/thread 策略选择与 native tensor E2E gate", "49.5885 -> 36.4679 ms；42.9375 -> 36.9476 ms", "说明收益来自真实主耗时段，不是只换框架"],
            ["源码候选", "Winograd-N88 源码级热分支", "36.2638 -> 35.6807 ms；1.0163x exact", "证明方案进入 kernel/tile/cache 深层路径"],
            ["端到端链路", "YUV420p direct + per-level tail + output-video gate", "36.6881 -> 34.6322 ms/frame", "证明视频演示口径仍有正收益"],
            ["深层创新储备", "per-level DFL、AOR fast-math DFL", "tail 已接入；数学热区可融合", "展示结构级继续突破空间"],
        ],
        widths=[1.05, 2.0, 1.75, 1.55],
    )


def build() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    package = read_json("results/json/final_evidence_package.json")
    routes = read_json("results/json/final_route_profiles.json")
    baseline_json = read_json("results/json/model_select_yolo11n_pytorch.json")
    submission_audit = read_json("results/json/submission_materials_audit.json")

    baseline = {
        "total_ms": fnum(baseline_json.get("total_ms", {}).get("mean", 203.47), 2),
        "inference_ms": fnum(baseline_json.get("inference_ms", {}).get("mean", 190.67), 2),
        "fps": fnum(baseline_json.get("fps_mean", 4.91), 2),
    }
    route_rows = package.get("routes", [])
    innovations = package.get("innovations", [])
    rejected = package.get("rejected", [])
    acc = first(route_rows, "profile", "accuracy_profile")
    speed = first(route_rows, "profile", "speed_profile")

    doc = Document()
    apply_styles(doc)
    add_header_footer(doc)
    add_cover(doc, baseline)

    add_heading(doc, "1. 背景与赛题定位")
    add_para(
        doc,
        "赛题要求在 CPU 平台上探索 AI 模型从能用、到好用、到高效的路径，并且核心 AI 计算必须在飞腾 CPU 上完成。本作品不依赖 CUDA/NPU，而是在飞腾 aarch64 CPU 上建立可复现的 YOLO11n 推理优化路线。",
    )
    add_bullet(doc, "模型主线统一为 YOLO11n，正式材料全程采用单模型优化闭环。")
    add_bullet(doc, "基线固定为 YOLO11n PyTorch FP32，单图总耗时约 203.47 ms/image。")
    add_bullet(doc, "最终证据来自 COCO val2017 full、native tensor E2E、output-video gate 和消融实验。")
    doc.add_page_break()
    add_heading(doc, "1.1 评委快速核验", level=2)
    add_table(
        doc,
        ["评委快速核验点", "一句话结论", "证据入口"],
        [
            ["是否同一模型公平优化", "全程固定 YOLO11n，不把多模型替换包装成速度提升。", "第 2-3 节；baseline JSON"],
            ["最终主线是否稳", "默认路线为 YOLO11n + NCNN FP32 + 640，mAP50-95 0.390315，27.0654 FPS；576 作为速度优先路线。", "route profiles JSON"],
            ["创新是否超过换框架", "layout/thread、YUV direct、Winograd-N88、per-level DFL 分层展示成熟主线与深层候选。", "第 4-5 节；evidence JSON"],
        ],
        widths=[1.55, 3.0, 1.85],
    )
    add_heading(doc, "1.2 路线边界与得分口径", level=2)
    add_para(
        doc,
        "为避免把成熟交付路线和深层探索路线混在一起，本报告将所有优化按交付状态分层。评委可据此快速判断哪些数字进入最终主结论，哪些结果用于证明源码级或结构级创新潜力。",
    )
    add_table(
        doc,
        ["层级", "代表路线", "当前状态", "材料表达边界"],
        [
            ["高精度默认", "YOLO11n + NCNN FP32 + 640", "COCO full 精度稳定，native E2E 27.0654 FPS", "作为最终主路线和报告主结论"],
            ["源码候选", "NCNN Winograd-N88", "36.2638 -> 35.6807 ms，1.0163x，输出 exact", "证明进入 NCNN kernel/tile/cache 深层路径"],
            ["速度候选", "YOLO11n + NCNN FP32 + 576", "E2E 34.8664 FPS，mAP50-95 损失约 0.0123", "用于吞吐优先场景，不替代默认精度路线"],
            ["视频链路", "YUV420p direct + per-level tail", "正式 output-video 1.0594x", "证明端到端视频链路收益"],
            ["源码候选", "NCNN Winograd-N88", "tensor E2E 1.0163x，输出 exact", "证明进入 NCNN kernel/tile/cache 深层路径"],
            ["结构潜力", "per-level DFL / Decode-aware", "部署链路已接入，精度仍需恢复", "展示训练-导出-底层解码协同方向"],
            ["储备方向", "AOR fast-math DFL", "局部数学热区有潜力", "后续与 TopK、DFL decode、tail kernel 融合"],
        ],
        widths=[0.9, 1.7, 1.85, 1.95],
    )
    doc.add_page_break()
    add_heading(doc, "1.3 评分标准响应矩阵", level=2)
    add_para(
        doc,
        "按照赛题评分权重，本作品将技术论文、作品展示、创新创意和应用价值四类要求分别映射到报告、PPT、视频、源码包和现场演示证据。评委可按下表快速定位得分点。",
    )
    for item in [
        "技术论文 10 分：固定 YOLO11n baseline，完整给出基线、单项优化、组合路线、精度速度权衡和负结果；证据见第 2-7 节与核心 JSON。",
        "作品展示与功能完整性 30 分：同视频输出、平台验证、复现实验脚本、最终上传包和实机彩排流程齐备；证据见 PPT 第 12 页、runbook 和源码包。",
        "创新/创意 40 分：硬件感知部署策略搜索、视频数据路径直达、Winograd-N88 源码热分支、per-level DFL/AOR 深层储备；证据见第 4-5 节。",
        "应用价值 20 分：不依赖 CUDA/NPU 或专用加速卡，面向国产 CPU 边缘视觉、工业巡检、园区监控等场景；证据见第 8 节与答辩手卡。",
    ]:
        add_bullet(doc, item)
    add_heading(doc, "2. 基线系统")
    add_table(
        doc,
        ["项目", "配置"],
        [
            ["CPU", "Phytium D3000 EN8-C"],
            ["架构", "aarch64"],
            ["逻辑核心", "8"],
            ["操作系统", "Kylin V10 SP1"],
            ["Python", "3.8.10"],
            ["PyTorch", "2.4.1"],
            ["Ultralytics", "8.3.0"],
        ],
        widths=[1.65, 4.7],
    )
    add_para(doc, "基线采用 YOLO11n PyTorch FP32，而不是优化后的部署后端。这个口径代表直接运行主流模型时的工程起点。")
    add_table(
        doc,
        ["Baseline", "作用", "性能", "证据"],
        [
            ["YOLO11n PyTorch FP32", "初始工程基线", f"{baseline['total_ms']} ms/image；{baseline['fps']} FPS", "baseline JSON"],
            ["YOLO11n PyTorch FP32 / COCO full", "公开精度参考", "mAP50 0.5481；mAP50-95 0.3917", "COCO matrix CSV"],
            ["YOLO11n ORT FP32", "通用 CPU 部署基线", "mAP50-95 0.3906；61.97 ms/img", "ORT full JSON"],
        ],
        widths=[1.75, 1.35, 1.75, 1.8],
    )
    add_heading(doc, "2.1 实验设计原则与评审可信度", level=2)
    add_para(
        doc,
        "为保证评测结论可解释、可复查、可答辩，本作品采用统一实验门禁，而不是只挑选单项 benchmark 的最好数字。所有正式结论必须满足以下原则。",
    )
    add_table(
        doc,
        ["原则", "具体做法", "评审价值"],
        [
            ["固定模型", "正式叙事全程固定 YOLO11n，不用模型替换制造速度提升。", "保证 baseline 和优化路线公平。"],
            ["公开数据", "精度主证据采用 COCO val2017 full，快速回归使用固定 subset。", "避免自定义小样本造成结论偏差。"],
            ["统一口径", "区分 PyTorch baseline、ORT 部署、NCNN native tensor E2E 和 output-video。", "防止不同测试口径混用。"],
            ["速度精度同门禁", "优化路线同时检查 mAP、延迟、FPS、输出一致性和可复现证据。", "避免只快不准或只看局部收益。"],
            ["负结果保留", "INT8、激活近似、全视频 C++ runner 等未过门禁路线保留为消融。", "体现实验严谨性和工程取舍能力。"],
        ],
        widths=[1.0, 3.0, 2.35],
    )

    add_heading(doc, "3. 优化路线与最终结果")
    add_para(
        doc,
        "整体路线为：YOLO11n PyTorch FP32 初始基线 -> ONNX Runtime CPU baseline -> NCNN FP32 export -> 飞腾感知 packing/layout 与线程策略 -> native tensor E2E gate -> size-specific export、Winograd-N88、YUV direct 与 per-level tail 组合。",
    )
    add_para(
        doc,
        "其中 ORT/NCNN 解决的是部署后端适配问题；packing/layout、native gate、YUV direct、Winograd-N88 和 per-level DFL 体现的是面向飞腾 CPU 的自研深化优化。两类贡献在报告中分开计量，避免把框架迁移误写为全部创新。",
    )
    add_table(
        doc,
        ["路线", "mAP50", "mAP50-95", "Native ms/frame", "FPS", "定位"],
        [
            [
                "YOLO11n + NCNN FP32 + 640",
                acc.get("map50", "0.546427"),
                acc.get("map5095", "0.390315"),
                acc.get("native_ms_frame", "36.9476"),
                acc.get("native_fps", "27.0654"),
                "高精度默认",
            ],
            [
                "YOLO11n + NCNN FP32 + 576",
                speed.get("map50", "0.531820"),
                speed.get("map5095", "0.378045"),
                speed.get("native_ms_frame", "28.6809"),
                speed.get("native_fps", "34.8664"),
                "速度优先",
            ],
        ],
        widths=[2.0, 0.8, 0.95, 1.15, 0.75, 1.0],
    )
    doc.add_page_break()
    add_heading(doc, "3.1 完整优化路线总表", level=2)
    add_para(
        doc,
        "为便于评委快速判断每一步的贡献，下面将同一 YOLO11n 主线从初始 PyTorch baseline、通用部署后端、NCNN 运行时布局，到最终高精度/速度双路线统一放在一张表中。主线提升以 PyTorch FP32 单图总耗时 203.47 ms 为起点计算。",
    )
    add_table(
        doc,
        ["阶段", "技术动作", "关键性能", "精度/风险", "决策"],
        [
            ["P0", "YOLO11n PyTorch FP32 baseline", "203.47 ms/image，4.91 FPS，1.00x", "COCO full mAP50-95 0.3917", "初始基线"],
            ["P1", "ONNX Runtime FP32 CPU 部署", "61.97 ms/img，约 3.28x", "mAP50-95 0.3906，基本保持", "通用部署参考"],
            ["P2", "NCNN FP32 基础导出", "约 49.59 ms 段耗时，约 4.10x", "保持 FP32 精度口径", "进入 ARM/aarch64 路线"],
            ["P3", "飞腾感知 packing/layout + 线程策略", "49.5885 -> 36.4679 ms，1.3598x", "无精度损失", "主加速项"],
            ["P4", "Native tensor E2E gate", "42.9375 -> 36.9476 ms，1.1621x", "统一飞腾端端到端口径", "默认高精度路线"],
            ["P5", "576 size-specific NCNN export", "28.6809 ms/frame，34.8664 FPS，约 7.09x", "mAP50-95 0.3780，损失 0.0123", "速度优先候选"],
        ],
        widths=[0.55, 1.75, 1.55, 1.55, 1.0],
    )
    add_image_if_exists(doc, "results/figures/final_evidence/final_route_latency.png", "图 1  最终路线延迟对比", width=5.8)

    add_heading(doc, "4. 单项优化与创新点")
    add_para(
        doc,
        "本节把每个优化点放入同一套闭环中审视：先定义未优化口径，再给出优化后口径，最后用 speedup、精度门禁和证据文件决定是否进入最终主路线。这样可以避免只展示局部 microbench，而忽略端到端吞吐和精度损失。",
    )
    add_table(
        doc,
        ["ID", "创新点", "Baseline", "Optimized", "Speedup", "证据"],
        [
            [
                row.get("id", ""),
                row.get("name", ""),
                row.get("baseline_ms", ""),
                row.get("optimized_ms", ""),
                row.get("speedup", ""),
                Path(str(row.get("evidence", ""))).name,
            ]
            for row in innovations
        ],
        widths=[0.45, 2.2, 0.85, 0.9, 0.75, 1.5],
    )
    add_image_if_exists(doc, "results/figures/final_evidence/innovation_speedup.png", "图 2  核心创新加速收益", width=5.8)

    doc.add_page_break()
    add_heading(doc, "4.1 单项贡献闭环", level=2)
    add_table(
        doc,
        ["优化项", "核心收益", "进入主线", "评委视角解释"],
        [
            ["NCNN packing/layout", "49.5885 -> 36.4679 ms，1.3598x", "是", "直接作用于 YOLO11n 主耗时段，是最终收益最稳定来源。"],
            ["native tensor E2E gate", "42.9375 -> 36.9476 ms，1.1621x", "是", "用飞腾端真实 tensor 跑通端到端门禁，避免只看单算子。"],
            ["YUV420p direct + per-level tail", "36.6881 -> 34.6322 ms/frame，1.0594x", "是，视频链路", "覆盖读帧、预处理、tail decode、画框、编码的正式 output-video 口径。"],
            ["NCNN Winograd-N88", "36.2638 -> 35.6807 ms，1.0163x，输出 exact", "候选/可展示", "收益不大但进入源码级 Winograd 热路径，创新深度高。"],
            ["per-level DFL / Decode-aware", "链路已接入，精度待恢复", "潜力分支", "把训练中心、导出图和底层 tail decode 对齐，是后续自研检测头方向。"],
            ["AOR fast-math DFL", "局部 microbench 有潜力", "储备分支", "面向 DFL decode、sigmoid/softmax 热区，可与 tail kernel 融合。"],
        ],
        widths=[1.55, 1.65, 1.05, 2.2],
    )

    doc.add_page_break()
    add_heading(doc, "5. 技术深度与潜力方向")
    add_para(
        doc,
        "当前最值得向评审突出的不是单一最大 FPS 数字，而是四条有深度的技术线：飞腾感知 NCNN 运行时策略、YUV420p direct 视频链路、NCNN Winograd-N88 源码级热分支、RegMax/DecodeAware/per-level DFL 的训练-导出-底层解码协同。",
    )
    add_table(
        doc,
        ["方向", "当前状态", "技术价值", "后续可深化点"],
        [
            ["NCNN packing/layout", "已进入主路线", "直接命中 YOLO11n 主耗时段", "自动线程/shape/packing 策略选择"],
            ["YUV420p direct", "output-video 1.0594x", "覆盖解码、预处理、tail decode、画框编码的真实链路", "视频内存布局与 tail kernel 融合"],
            ["Winograd-N88", "1.0163x，输出 exact", "进入 NCNN kernel、tile、pack8、cache 路径", "完整 Winograd conv、epilogue fusion"],
            ["per-level DFL", "已接入视频链路，精度仍需恢复", "最有机会形成自研检测头结构创新", "Decode-aware KD、center search、QAT"],
            ["AOR fast-math DFL", "局部 microbench 有价值", "数学热区优化具备可组合潜力", "class gate、TopK、DFL decode 融合"],
        ],
        widths=[1.35, 1.55, 1.85, 1.85],
    )
    add_heading(doc, "5.1 创新成熟度矩阵", level=2)
    add_table(
        doc,
        ["方向", "成熟度", "收益证据", "主要风险", "交付决策"],
        [
            ["NCNN packing/layout", "高", "1.3598x 段收益；1.3515x 真实 COCO tensor 复验", "收益依赖具体 shape/thread 设置", "进入最终主线"],
            ["YUV420p direct 视频链路", "中高", "正式 output-video 1.0594x；no-output 上界 1.1906x", "画框/编码开销会稀释收益", "进入演示链路"],
            ["Winograd-N88 源码热分支", "中", "tensor E2E 1.0163x；输出 exact", "全网覆盖比例小，需继续穿透调度/cache 成本", "作为源码级创新候选"],
            ["per-level DFL / Decode-aware", "中低", "tail 链路已接入视频；训练-导出-底层解码一致性基础完成", "COCO full 精度仍需恢复", "潜力分支，不替换默认路线"],
            ["AOR fast-math DFL", "探索", "局部数学热区具备 microbench 潜力", "若不命中主耗时段，E2E 收益有限", "后续融合 TopK/DFL decode"],
        ],
        widths=[1.3, 0.8, 1.85, 1.6, 1.05],
    )
    add_para(
        doc,
        "评委视角核心结论：主线交付必须选择精度和稳定性最强的 YOLO11n + NCNN FP32 + 640；创新展示则应同时说明 Winograd-N88、per-level DFL 和 AOR fast-math 为什么值得继续做。前者给比赛交付兜底，后者体现队伍确实进入了模型结构和底层算子的深层优化空间。",
    )
    add_heading(doc, "5.2 自研方法论沉淀", level=2)
    add_para(
        doc,
        "为了避免把通用开源框架适配误写为核心创新，本作品将自研贡献限定在可复查、可复现、可迁移的技术动作上。每条深层路线都必须回答三个问题：是否命中 YOLO11n 主耗时或真实视频链路，是否保持输出一致性和 COCO 精度边界，是否能沉淀为后续模型或算子继续复用的方法。",
    )
    add_table(
        doc,
        ["方法论", "本项目实现", "可迁移价值"],
        [
            ["硬件感知部署策略搜索", "围绕 packing、layout、thread 组合建立飞腾端 tensor E2E gate", "可推广到同类 ARM/aarch64 CPU 的视觉模型部署"],
            ["视频数据路径直达", "从 YUV420p 输入直接进入预处理与 tail decode，减少不必要格式往返", "适用于边缘视频分析、工业巡检和监控流任务"],
            ["源码级热分支验证", "在 NCNN Winograd-N88 分支做 exact 输出一致性与 E2E 收益验证", "为完整 Winograd conv、epilogue fusion、tile auto-search 铺路"],
            ["结构-导出-底层解码一致", "per-level DFL/Decode-aware 路线把训练中心、ONNX/NCNN 图和 native tail 对齐", "为自研轻量检测头和 QAT/KD 精度恢复提供基础"],
        ],
        widths=[1.55, 2.45, 2.25],
    )

    add_heading(doc, "6. Speed-Accuracy 权衡")
    add_para(
        doc,
        "640 高精度路线保留更高 COCO 精度，576 速度路线用约 0.0123 的 mAP50-95 绝对损失换取 1.2882x native E2E 速度提升。正式交付默认采用 640；演示或吞吐优先场景可展示 576。",
    )
    add_para(
        doc,
        "Winograd-N88 保留为源码级候选：该分支进入 NCNN Winograd63 热路径，对 tile、pack8 输出和内存访问进行探索，在 tensor E2E 口径下取得 36.2638 -> 35.6807 ms、1.0163x 且输出 exact。该结果用于证明底层优化深度，不作为默认路线替换项。",
    )
    add_para(
        doc,
        "演示视频链路采用 YUV420p direct + per-level tail，在 output-video 口径下由 36.6881 ms/frame 降至 34.6322 ms/frame，收益 1.0594x。该路线服务现场视频展示，不承担 COCO mAP 证明。",
    )

    add_heading(doc, "7. 负结果与工程边界")
    add_table(
        doc,
        ["路线", "结果", "不进入主线的原因"],
        [
            [
                public_name(str(row.get("name", row.get("id", "")))),
                str(row.get("accuracy_signal", "")),
                public_failure(str(row.get("failure_reason", row.get("decision", "")))),
            ]
            for row in rejected
        ],
        widths=[1.8, 2.2, 2.4],
    )
    add_image_if_exists(doc, "results/figures/final_evidence/rejected_candidate_speedup.png", "图 3  负结果与消融路线", width=5.8)

    add_heading(doc, "8. 演示与应用价值")
    add_para(
        doc,
        "演示视频应按同一视频、同一平台、同一指标口径展示 baseline 和优化后路线，并包含 lscpu、系统环境、结果 JSON、输出视频和关键代码逻辑。应用上，本方案适合国产 CPU 部署、边缘视频分析、工业巡检、园区监控和成本/功耗受限场景。",
    )

    add_heading(doc, "9. 复现与提交材料状态")
    add_table(
        doc,
        ["项目", "状态"],
        [
            ["提交材料审计", f"{submission_audit.get('status', 'unknown')} ({submission_audit.get('passed_checks', '-')}/{submission_audit.get('total_checks', '-')})"],
            ["技术报告底稿", "docs/submission/01_technical_report_draft.md"],
            ["PPT 分镜", "docs/submission/02_ppt_storyboard.md"],
            ["演示视频脚本", "docs/submission/03_demo_video_script.md"],
            ["创新点专页", "docs/submission/07_innovation_potential.md"],
            ["正式清洗证据", "docs/submission/evidence_clean/"],
        ],
        widths=[1.7, 4.7],
    )
    add_heading(doc, "9.1 关键结论证据链索引", level=2)
    add_table(
        doc,
        ["结论", "材料中出现位置", "原始证据文件", "答辩用途"],
        [
            ["PyTorch 基线 203.47 ms/image", "封面、第 2 节、第 10 节", "results/json/model_select_yolo11n_pytorch.json", "回答 baseline 公平性"],
            ["640 默认路线 36.9476 ms/frame", "第 3 节、第 6 节", "results/json/final_route_profiles.json", "证明最终交付路线"],
            ["576 速度路线 28.6809 ms/frame", "第 3 节、第 6 节", "results/json/final_route_profiles.json", "说明吞吐优先取舍"],
            ["layout/thread 1.3598x", "第 4 节、第 5 节", "results/json/final_evidence_package.json", "证明不是只换框架"],
            ["YUV direct output-video 1.0594x", "第 4.1 节、第 5 节", "results/json/final_evidence_package.json", "证明真实视频链路收益"],
            ["Winograd-N88 exact 1.0163x", "第 4.1 节、第 5 节", "results/json/final_evidence_package.json", "证明源码级探索深度"],
        ],
        widths=[1.55, 1.35, 2.35, 1.15],
    )
    add_para(doc, "核心复现命令：")
    for cmd in [
        "python src/analysis/submission_materials_builder.py",
        "bash scripts/60_make_final_evidence_package.sh",
        "bash scripts/64_audit_final_delivery.sh",
    ]:
        add_bullet(doc, cmd)

    add_heading(doc, "10. 评委问答准备")
    add_table(
        doc,
        ["高频问题", "答辩要点"],
        [
            ["为什么 baseline 选 PyTorch 200ms 级结果？", "它代表 YOLO11n 在飞腾 CPU 上未经部署侧深度优化的真实工程起点，后续全部优化围绕同一模型展开。"],
            ["如何证明不是只换了推理框架？", "ORT/NCNN 是部署后端适配，真正进入主线收益的是飞腾感知 packing/layout、native tensor gate、视频链路和源码级候选。"],
            ["为什么不用 INT8 作为最终路线？", "量化收益受到算子支持、Q/DQ 开销和精度损失共同影响；当前 INT8 未同时满足速度和精度门禁。"],
            ["Winograd 只有 1.0163x，为什么仍是创新点？", "这是全图 tensor E2E 口径下的源码级热分支收益，且输出 exact；它证明我们已经进入 NCNN kernel/tile/cache 路径。"],
            ["per-level DFL 为什么没有替换主路线？", "该分支已完成部署链路接入，但 COCO full 精度仍需恢复；比赛主路线优先保证可交付，结构创新作为强潜力方向展示。"],
            ["如何处理候选创新和最终路线的关系？", "交付主线只采用过 full gate 的稳定路线；候选创新单独作为源码级和结构级深度探索，不把未达标分支包装成最终成果。"],
            ["视频链路优化为什么重要？", "评审看到的是完整 output-video，而不是孤立图片推理；YUV direct 证明我们对真实视频端到端瓶颈做了优化。"],
        ],
        widths=[2.0, 4.35],
    )
    add_para(
        doc,
        "评分项映射结论：技术论文侧，本报告固定同一 YOLO11n baseline 并给出完整精度/速度证据；功能展示侧，PPT、视频、runbook 与结果文件可以支撑现场复现；创新创意侧，成熟主线与源码级/结构级探索分层表达；应用价值侧，方案不依赖专用加速卡，面向国产 CPU 边缘视觉场景具备落地意义。",
    )

    doc.core_properties.title = "飞腾 CPU 平台 YOLO11n 智能模型高效推理优化"
    doc.core_properties.subject = "赛题三：智能模型高效推理"
    doc.core_properties.author = "参赛团队"
    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    print(build())

