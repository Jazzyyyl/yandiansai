from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from lxml import etree

try:
    from build_refined_paper_figures import main as build_refined_paper_figures
except Exception:  # pragma: no cover - figure generation is a best-effort pre-step.
    build_refined_paper_figures = None


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "submission" / "final"
OUT_DOCX = OUT_DIR / "赛题三_技术论文_YOLO11n飞腾CPU高效推理.docx"
OUT_PDF = OUT_DIR / "赛题三_技术论文_YOLO11n飞腾CPU高效推理.pdf"

TITLE = "面向飞腾 CPU 的 YOLO11n 端到端高效推理与协同优化"
SONG = "宋体"
HEI = "黑体"
INK = RGBColor(0, 0, 0)
TABLE_FILL = "F2F4F7"
BLUE = RGBColor(31, 77, 120)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKGREL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
NS = {"w": W_NS, "r": R_NS, "rel": PKGREL_NS, "ct": CT_NS}


def read_json(rel: str) -> dict[str, Any]:
    path = ROOT / rel
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def first(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
    for row in rows:
        if str(row.get(key)) == value:
            return row
    return {}


def fnum(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def short_decision(value: Any) -> str:
    mapping = {
        "promote_primary": "主线采用",
        "support_primary": "主线佐证",
        "promote_measurement_harness": "测量流程",
        "promote_speed_profile": "速度候选",
        "mainline_source_candidate_relaxed_gate": "源码候选",
        "promote_combo_candidate": "组合候选",
    }
    return mapping.get(str(value), str(value))


def failure_reason_cn(name: Any, fallback: Any = "") -> str:
    mapping = {
        "HardSwish Conv-SiLU approximation": "有局部速度收益，但 subset-500 mAP50 下降 0.0827，精度损失超过预设阈值。",
        "FastSiLU-LUT512 fused activation": "激活近似误差很低，但端到端几乎无加速，说明瓶颈不在该函数。",
        "Full NCNN INT8": "速度低于 FP32，且平均候选框从 9.21 降至 0.91，存在明显检测抑制。",
        "Protected mixed-INT8 islands": "局部候选保留尚可，但量化/反量化开销吞掉收益，图级性能下降。",
        "Attention/C2PSA no-training ablation": "无训练直接消融导致候选保留不足，速度收益下界也不足以支撑主线。",
        "Native full-video C++ runner": "完整 C++ 视频环节受 FFmpeg I/O 与手写预处理影响，未快于现有演示链路。",
    }
    return mapping.get(str(name), str(fallback))


def innovation_name_cn(name: Any) -> str:
    mapping = {
        "Phytium-aware NCNN packing/layout": "飞腾感知 NCNN packing/layout",
        "Packing/layout real-image confirmation": "真实图像 tensor 复验",
        "Native tensor E2E harness": "Native tensor E2E 测试",
        "Size-specific NCNN 576 export": "576 固定尺寸导出",
        "NCNN Winograd-N88 source-level hot branch": "Winograd-N88 源码热分支",
        "Per-level tail + YUV420p direct video chain": "Per-level tail + YUV420p direct 视频链路",
        "Per-level tail + YUV420p direct output-video path": "YUV direct 正式视频输出链路",
    }
    return mapping.get(str(name), str(name))


def set_run_font(run, name: str = SONG, size: float | None = None, bold: bool | None = None, color: RGBColor | None = None) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_paragraph_font(paragraph, name: str, size: float, bold: bool = False, color: RGBColor | None = None) -> None:
    for run in paragraph.runs:
        set_run_font(run, name=name, size=size, bold=bold, color=color or INK)


def set_fixed_line(paragraph, pt: float = 20) -> None:
    paragraph.paragraph_format.line_spacing = Pt(pt)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY


def apply_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)
    section.different_first_page_header_footer = False

    normal = doc.styles["Normal"]
    normal.font.name = SONG
    normal._element.rPr.rFonts.set(qn("w:ascii"), SONG)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), SONG)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    normal.font.size = Pt(12)
    normal.font.color.rgb = INK
    normal.paragraph_format.first_line_indent = Pt(24)
    normal.paragraph_format.line_spacing = Pt(20)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    normal.paragraph_format.space_after = Pt(0)

    style_map = [
        ("Heading 1", HEI, 18, WD_ALIGN_PARAGRAPH.CENTER, 12, 8),
        ("Heading 2", HEI, 14, WD_ALIGN_PARAGRAPH.LEFT, 10, 6),
        ("Heading 3", HEI, 12, WD_ALIGN_PARAGRAPH.LEFT, 8, 4),
    ]
    for style_name, font, size, align, before, after in style_map:
        style = doc.styles[style_name]
        style.font.name = font
        style._element.rPr.rFonts.set(qn("w:ascii"), font)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), font)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), font)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = INK
        style.paragraph_format.alignment = align
        style.paragraph_format.first_line_indent = Pt(0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = Pt(20)
        style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        style.paragraph_format.keep_with_next = True


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    set_run_font(run, SONG, 10.5)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def clear_header_footer(section) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    for p in section.header.paragraphs:
        p.text = ""
    for p in section.footer.paragraphs:
        p.text = ""


def restart_page_number(section, start: int = 1) -> None:
    sect_pr = section._sectPr
    pg_num = sect_pr.find(qn("w:pgNumType"))
    if pg_num is None:
        pg_num = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num)
    pg_num.set(qn("w:start"), str(start))


def add_header_footer(section) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    header_p.paragraph_format.space_after = Pt(0)
    set_fixed_line(header_p, 12)
    header_p.text = ""
    run1 = header_p.add_run("第二十一届中国研究生电子设计竞赛")
    set_run_font(run1, SONG, 10.5)
    header_p.add_run("\n")
    run2 = header_p.add_run(TITLE)
    set_run_font(run2, SONG, 10.5)

    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_p.paragraph_format.space_after = Pt(0)
    set_fixed_line(footer_p, 12)
    footer_p.text = ""
    add_page_number(footer_p)


def add_h1(doc: Document, text: str, page_break_before: bool = True) -> None:
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.page_break_before = page_break_before
    set_fixed_line(p)
    p.add_run(text)
    set_paragraph_font(p, HEI, 18, True)


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p)
    p.add_run(text)
    set_paragraph_font(p, HEI, 14, True)


def add_h3(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 3")
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p)
    p.add_run(text)
    set_paragraph_font(p, HEI, 12, True)


def add_body(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(24) if indent else Pt(0)
    set_fixed_line(p)
    p.paragraph_format.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    set_run_font(r, SONG, 12)


def add_keywords(doc: Document, keywords: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p)
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run("关键词：")
    set_run_font(r1, SONG, 12, True)
    r2 = p.add_run(keywords)
    set_run_font(r2, SONG, 12)


def add_center_heading(doc: Document, text: str, size: float = 18, font: str = HEI) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(8)
    set_fixed_line(p)
    p.add_run(text)
    set_paragraph_font(p, font, size, True)


def add_cover(doc: Document) -> None:
    clear_header_footer(doc.sections[0])
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p, 28)
    r = p.add_run("第二十一届中国研究生电子设计竞赛")
    set_run_font(r, HEI, 26, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p, 28)
    r = p.add_run("技术论文")
    set_run_font(r, HEI, 26, True)

    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p, 24)
    r = p.add_run("论文题目：")
    set_run_font(r, HEI, 18, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p, 24)
    r = p.add_run(TITLE)
    set_run_font(r, HEI, 18, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    set_fixed_line(p, 22)
    r = p.add_run("End-to-End Efficient Inference and Collaborative Optimization of YOLO11n on Phytium CPU")
    set_run_font(r, HEI, 15, True)

    for _ in range(4):
        doc.add_paragraph()

    for label in ["参赛单位：", "队伍名称：", "指导老师：", "参赛队员：", "完成时间：2026年6月"]:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Cm(5.0)
        set_fixed_line(p, 26)
        r = p.add_run(label)
        set_run_font(r, HEI, 15, True)


def add_toc_field(paragraph) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = r'TOC \o "1-3" \h \z \u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "目录将在打开或导出时自动更新"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(placeholder)
    run._r.append(fld_end)


def add_toc_line(doc: Document, title: str, page: int | str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.left_indent = Pt(0 if level == 1 else 24 if level == 2 else 48)
    p.paragraph_format.space_after = Pt(0)
    set_fixed_line(p, 18)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r = p.add_run(title)
    set_run_font(r, SONG, 12 if level > 1 else 12, bold=(level == 1))
    r2 = p.add_run("\t" + str(page))
    set_run_font(r2, SONG, 12)


def add_static_toc(doc: Document) -> None:
    toc = [
        ("1 背景与意义分析", 1, 1),
        ("1.1 赛题背景与工程挑战", 1, 2),
        ("1.2 作品目标与评分导向自评", 1, 2),
        ("2 基线系统与实验环境", 3, 1),
        ("2.1 硬件平台", 3, 2),
        ("2.2 软件环境与基线模型", 3, 2),
        ("3 高效推理优化技术方案与实现细节", 4, 1),
        ("3.1 总体优化闭环", 4, 2),
        ("3.2 推理后端图优化", 5, 2),
        ("3.3 飞腾感知 NCNN packing/layout/thread 策略", 5, 2),
        ("3.4 Native tensor E2E 测试", 6, 2),
        ("3.5 视频数据路径优化", 6, 2),
        ("3.6 源码级 Winograd-N88 热分支", 7, 2),
        ("3.7 模型结构与检测头协同探索", 7, 2),
        ("4 实验设计与性能对比分析", 10, 1),
        ("4.1 实验设计原则", 10, 2),
        ("4.2 主路线性能对比", 10, 2),
        ("4.3 单项优化贡献", 11, 2),
        ("4.4 负结果与工程取舍", 12, 2),
        ("4.5 Speed-Accuracy 权衡", 13, 2),
        ("4.6 自研 Decode-Aware DFL 路线证据", 14, 2),
        ("5 创新点总结", 15, 1),
        ("5.1 硬件感知部署策略搜索", 15, 2),
        ("5.2 视频数据路径直达", 15, 2),
        ("5.3 源码级热分支探索", 16, 2),
        ("5.4 自研 Decode-Aware DFL 协同优化路线", 16, 2),
        ("5.5 负结果消融与证据链", 17, 2),
        ("6 应用前景与可复现性", 18, 1),
        ("6.1 应用前景", 18, 2),
        ("6.2 可复现性与提交材料", 18, 2),
        ("6.3 下一步计划", 18, 2),
        ("7 结论", 19, 1),
        ("参考资料", 19, 2),
    ]
    for title, page, level in toc:
        add_toc_line(doc, title, page, level)


def add_front_matter(doc: Document, base_total: str, base_fps: str, main_speedup: str, acc: dict[str, Any]) -> None:
    add_cover(doc)
    doc.add_page_break()

    add_center_heading(doc, "摘  要", 18, HEI)
    add_body(
        doc,
        "本作品围绕赛题三“智能模型高效推理”，在飞腾 D3000 EN8-C aarch64 CPU 上构建 YOLO11n 目标检测模型的系统级优化闭环。作品以 YOLO11n PyTorch FP32 作为真实工程基线，单图总耗时为 "
        f"{base_total} ms/image、吞吐约 {base_fps} FPS；通过后端图优化、NCNN 运行时策略、飞腾感知 packing/layout/thread、native tensor E2E 测试、固定尺寸导出和视频数据路径优化，最终形成 640 高精度默认路线与 576 速度优先路线。默认路线在 COCO val2017 full 上取得 mAP50 0.546427、mAP50-95 0.390315，在飞腾端 native tensor E2E 口径下达到 {acc.get('native_ms_frame', '36.9476')} ms/frame、{acc.get('native_fps', '27.0654')} FPS，相比 PyTorch 基线提升约 {main_speedup} 倍；正式视频演示中，PyTorch 基线为 3.60 FPS，NCNN 优化路线为 23.95 FPS，墙钟同步对比提升 6.65 倍。",
    )
    add_body(
        doc,
        "在默认交付路线之外，本文进一步构建自研 Decode-Aware DFL 协同优化路线，把检测头结构、DFL 中心设计、ONNX/NCNN 导出图、native multi-level tail decoder 与 AArch64 fast-math 纳入同一技术链。该分支定位为下一代主线升级方向：它不简单追求单点加速，而是研究“训练语义、导出语义、底层解码语义一致”的模型-算子联合优化，为后续把结构创新并入主分支提供明确技术路径。全文按“稳定交付方案、统一验证流程、下一代升级路线”组织，力求同时呈现作品在飞腾 CPU 上的工程成熟度与持续创新潜力。",
    )
    add_keywords(doc, "飞腾 CPU；YOLO11n；NCNN；Decode-Aware DFL；端到端推理；模型-算子协同优化；Winograd")

    doc.add_page_break()
    add_center_heading(doc, "Abstract", 18, HEI)
    add_body(
        doc,
        "This paper presents a system-level optimization workflow for YOLO11n object detection on the Phytium D3000 EN8-C aarch64 CPU. Starting from the PyTorch FP32 baseline, the work builds a reproducible inference pipeline through ONNX/NCNN graph deployment, Phytium-aware packing, layout and thread configuration, native tensor end-to-end benchmarking, fixed-shape export, and video data-path optimization. The final 640 accuracy-oriented route achieves 0.546427 mAP50 and 0.390315 mAP50-95 on COCO val2017 full, while reducing native tensor latency from the PyTorch baseline to 36.9476 ms/frame on the Phytium CPU. In the official video demonstration, the optimized NCNN route reaches 23.95 FPS compared with 3.60 FPS for the PyTorch baseline.",
    )
    add_body(
        doc,
        "Beyond the deliverable route, the paper further develops a self-designed Decode-Aware DFL co-optimization route. It connects detection-head structure, DFL center design, ONNX/NCNN export semantics, native multi-level tail decoding, and AArch64 fast-math kernels into a single model-kernel co-design path. This route is positioned as the next-generation upgrade direction because its benefits can be accumulated across model structure, export consistency and low-level decoding kernels.",
    )
    add_keywords(doc, "Phytium CPU; YOLO11n; NCNN; Decode-Aware DFL; end-to-end inference; model-kernel co-optimization")

    doc.add_page_break()
    add_center_heading(doc, "目  录", 16, HEI)
    add_static_toc(doc)

    body_section = doc.add_section(WD_SECTION.NEW_PAGE)
    body_section.page_width = Cm(21)
    body_section.page_height = Cm(29.7)
    body_section.top_margin = Cm(2.54)
    body_section.bottom_margin = Cm(2.54)
    body_section.left_margin = Cm(3.0)
    body_section.right_margin = Cm(3.0)
    body_section.header_distance = Cm(1.5)
    body_section.footer_distance = Cm(1.5)
    restart_page_number(body_section, 1)
    add_header_footer(body_section)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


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
        element.set(qn("w:color"), "BFC7D5")


def set_cell_text(cell, text: Any, bold: bool = False, size: float = 10.5, line_pt: float = 14) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    set_fixed_line(p, line_pt)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.text = ""
    r = p.add_run(str(text))
    set_run_font(r, SONG, size, bold)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:tblHeader")) is None:
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        tr_pr.append(tbl_header)


def add_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[Any]],
    widths: list[float],
    body_size: float = 10.0,
    body_line_pt: float = 14,
    header_size: float = 10.5,
    header_line_pt: float = 14,
) -> None:
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    set_fixed_line(cap, 16)
    cap.add_run(caption)
    set_paragraph_font(cap, SONG, 10.5, True)

    max_width = 5.82
    total_width = sum(widths) if widths else max_width
    scale = min(1.0, max_width / total_width) if total_width else 1.0
    scaled_widths = [max(0.55, w * scale) for w in widths]

    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.allow_autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])
    for idx, width in enumerate(scaled_widths):
        table.columns[idx].width = Inches(width)
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = Inches(scaled_widths[idx])
        set_cell_shading(cell, TABLE_FILL)
        set_cell_text(cell, header, bold=True, size=header_size, line_pt=header_line_pt)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].width = Inches(scaled_widths[idx])
            set_cell_text(cells[idx], value, size=body_size, line_pt=body_line_pt)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, rel_path: str, caption: str, width_in: float = 5.8) -> None:
    path = ROOT / rel_path
    if not path.exists():
        return
    width_in = min(width_in, 5.75)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.space_after = Pt(8)
    set_fixed_line(cap, 16)
    cap.add_run(caption)
    set_paragraph_font(cap, SONG, 10.5)


def _xml_bytes(root: etree._Element) -> bytes:
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")


def _read_xml(z: zipfile.ZipFile, name: str) -> etree._Element:
    return etree.fromstring(z.read(name))


def _next_rid(rels_root: etree._Element) -> str:
    max_n = 0
    for rel in rels_root.findall(f"{{{PKGREL_NS}}}Relationship"):
        rid = rel.get("Id") or ""
        if rid.startswith("rId"):
            try:
                max_n = max(max_n, int(rid[3:]))
            except ValueError:
                pass
    return f"rId{max_n + 1}"


def _make_empty_footnotes() -> etree._Element:
    root = etree.Element(f"{{{W_NS}}}footnotes", nsmap={"w": W_NS, "r": R_NS})
    for note_id, tag in [("-1", "separator"), ("0", "continuationSeparator")]:
        note = etree.SubElement(root, f"{{{W_NS}}}footnote")
        note.set(f"{{{W_NS}}}id", note_id)
        p = etree.SubElement(note, f"{{{W_NS}}}p")
        r = etree.SubElement(p, f"{{{W_NS}}}r")
        etree.SubElement(r, f"{{{W_NS}}}{tag}")
    return root


def _next_note_id(notes_root: etree._Element) -> int:
    ids = []
    for note in notes_root.findall(f"{{{W_NS}}}footnote"):
        try:
            value = int(note.get(f"{{{W_NS}}}id"))
        except Exception:
            continue
        if value >= 1:
            ids.append(value)
    return max(ids) + 1 if ids else 1


def _append_footnote(notes_root: etree._Element, note_id: int, text: str) -> None:
    note = etree.SubElement(notes_root, f"{{{W_NS}}}footnote")
    note.set(f"{{{W_NS}}}id", str(note_id))
    p = etree.SubElement(note, f"{{{W_NS}}}p")
    r1 = etree.SubElement(p, f"{{{W_NS}}}r")
    etree.SubElement(r1, f"{{{W_NS}}}footnoteRef")
    r2 = etree.SubElement(p, f"{{{W_NS}}}r")
    t = etree.SubElement(r2, f"{{{W_NS}}}t")
    t.text = " " + text


def _insert_footnote_reference(doc_root: etree._Element, marker: str, note_id: int) -> None:
    for t in doc_root.xpath(".//w:t", namespaces=NS):
        if t.text and marker in t.text:
            t.text = t.text.replace(marker, "")
            r = t.getparent()
            while r is not None and r.tag != f"{{{W_NS}}}r":
                r = r.getparent()
            if r is None:
                continue
            parent = r.getparent()
            idx = parent.index(r)
            new_r = etree.Element(f"{{{W_NS}}}r")
            ref = etree.SubElement(new_r, f"{{{W_NS}}}footnoteReference")
            ref.set(f"{{{W_NS}}}id", str(note_id))
            parent.insert(idx + 1, new_r)
            return
    raise RuntimeError(f"footnote marker not found: {marker}")


def _ensure_footnote_rels(rels_root: etree._Element) -> None:
    rel_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes"
    for rel in rels_root.findall(f"{{{PKGREL_NS}}}Relationship"):
        if rel.get("Type") == rel_type:
            return
    rel = etree.SubElement(rels_root, f"{{{PKGREL_NS}}}Relationship")
    rel.set("Id", _next_rid(rels_root))
    rel.set("Type", rel_type)
    rel.set("Target", "footnotes.xml")


def _ensure_footnote_content_type(ct_root: etree._Element) -> None:
    for override in ct_root.findall(f"{{{CT_NS}}}Override"):
        if override.get("PartName") == "/word/footnotes.xml":
            return
    override = etree.SubElement(ct_root, f"{{{CT_NS}}}Override")
    override.set("PartName", "/word/footnotes.xml")
    override.set("ContentType", "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml")


def _style_footnotes(notes_root: etree._Element) -> None:
    for run in notes_root.xpath(".//w:footnote[@w:id!='-1' and @w:id!='0']//w:r", namespaces=NS):
        rpr = run.find(f"{{{W_NS}}}rPr")
        if rpr is None:
            rpr = etree.Element(f"{{{W_NS}}}rPr")
            run.insert(0, rpr)
        rfonts = rpr.find(f"{{{W_NS}}}rFonts")
        if rfonts is None:
            rfonts = etree.SubElement(rpr, f"{{{W_NS}}}rFonts")
        for attr in ["ascii", "hAnsi", "eastAsia"]:
            rfonts.set(f"{{{W_NS}}}{attr}", SONG)
        sz = rpr.find(f"{{{W_NS}}}sz")
        if sz is None:
            sz = etree.SubElement(rpr, f"{{{W_NS}}}sz")
        sz.set(f"{{{W_NS}}}val", "18")
        sz_cs = rpr.find(f"{{{W_NS}}}szCs")
        if sz_cs is None:
            sz_cs = etree.SubElement(rpr, f"{{{W_NS}}}szCs")
        sz_cs.set(f"{{{W_NS}}}val", "18")


def _ensure_continuous_footnote_numbering(settings_root: etree._Element) -> None:
    footnote_pr = settings_root.find(f"{{{W_NS}}}footnotePr")
    if footnote_pr is None:
        footnote_pr = etree.SubElement(settings_root, f"{{{W_NS}}}footnotePr")
    num_fmt = footnote_pr.find(f"{{{W_NS}}}numFmt")
    if num_fmt is None:
        num_fmt = etree.SubElement(footnote_pr, f"{{{W_NS}}}numFmt")
    num_fmt.set(f"{{{W_NS}}}val", "decimalEnclosedCircle")
    num_restart = footnote_pr.find(f"{{{W_NS}}}numRestart")
    if num_restart is None:
        num_restart = etree.SubElement(footnote_pr, f"{{{W_NS}}}numRestart")
    num_restart.set(f"{{{W_NS}}}val", "continuous")


def _request_field_update(settings_root: etree._Element) -> None:
    update_fields = settings_root.find(f"{{{W_NS}}}updateFields")
    if update_fields is None:
        update_fields = etree.SubElement(settings_root, f"{{{W_NS}}}updateFields")
    update_fields.set(f"{{{W_NS}}}val", "true")


def insert_footnotes(docx_path: Path, notes: list[tuple[str, str]]) -> None:
    tmp = docx_path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(docx_path, "r") as zin:
        doc_root = _read_xml(zin, "word/document.xml")
        notes_root = _read_xml(zin, "word/footnotes.xml") if "word/footnotes.xml" in zin.namelist() else _make_empty_footnotes()
        for marker, text in notes:
            note_id = _next_note_id(notes_root)
            _append_footnote(notes_root, note_id, text)
            _insert_footnote_reference(doc_root, marker, note_id)
        _style_footnotes(notes_root)

        rels_root = _read_xml(zin, "word/_rels/document.xml.rels")
        _ensure_footnote_rels(rels_root)
        ct_root = _read_xml(zin, "[Content_Types].xml")
        _ensure_footnote_content_type(ct_root)
        settings_root = _read_xml(zin, "word/settings.xml")
        _ensure_continuous_footnote_numbering(settings_root)
        _request_field_update(settings_root)

        overrides = {
            "word/document.xml": _xml_bytes(doc_root),
            "word/footnotes.xml": _xml_bytes(notes_root),
            "word/_rels/document.xml.rels": _xml_bytes(rels_root),
            "[Content_Types].xml": _xml_bytes(ct_root),
            "word/settings.xml": _xml_bytes(settings_root),
        }
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            existing = {info.filename for info in zin.infolist()}
            for info in zin.infolist():
                if info.filename in overrides:
                    zout.writestr(info.filename, overrides[info.filename])
                else:
                    zout.writestr(info, zin.read(info.filename))
            for name, data in overrides.items():
                if name not in existing:
                    zout.writestr(name, data)
    shutil.move(str(tmp), str(docx_path))


def build() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if build_refined_paper_figures is not None:
        build_refined_paper_figures()
    baseline = read_json("results/json/model_select_yolo11n_pytorch.json")
    evidence = read_json("results/json/final_evidence_package.json")
    routes = evidence.get("routes", [])
    innovations = evidence.get("innovations", [])
    rejected = evidence.get("rejected", [])
    acc = first(routes, "profile", "accuracy_profile")
    speed = first(routes, "profile", "speed_profile")

    base_total = fnum(baseline.get("total_ms", {}).get("mean", 203.47), 2)
    base_infer = fnum(baseline.get("inference_ms", {}).get("mean", 190.67), 2)
    base_fps = fnum(baseline.get("fps_mean", 4.91), 2)
    main_speedup = fnum(float(base_total) / float(acc.get("native_ms_frame", 36.9476)), 2)

    doc = Document()
    apply_styles(doc)
    add_front_matter(doc, base_total, base_fps, main_speedup, acc)

    add_h1(doc, "1 背景与意义分析", page_break_before=False)
    add_h2(doc, "1.1 赛题背景与工程挑战")
    add_body(
        doc,
        "智能视觉模型在边缘部署中面临两类典型矛盾：一方面，目标检测模型需要在复杂图像或视频输入上保持较高的检测精度；另一方面，国产 CPU、低功耗边缘盒子和无专用加速卡场景对功耗、成本、可维护性和软硬件可控性有更严格要求。赛题要求核心 AI 计算必须在飞腾 CPU 上完成，因此不能把性能提升简单归因于 CUDA、NPU 或其他专用加速硬件，而必须在 CPU 用户态推理路径内寻找可解释、可复现、可推广的优化空间。",
    )
    add_body(
        doc,
        "本作品的研究意义在于验证一条从“能用”到“好用”再到“高效”的完整路径：首先保证主流 YOLO11n 模型可在飞腾 CPU 上稳定运行；其次通过 ONNX/NCNN 等适合 ARM/aarch64 的部署后端降低通用框架开销；最后围绕飞腾 CPU 的线程、内存布局、视频输入格式和底层热分支进行更深层的工程优化。与仅更换模型或只展示单算子 microbench 的方案不同，本作品坚持以同一 YOLO11n 单模型为主线，所有正式结论都同时接受公开数据集精度验证和飞腾端端到端性能测试。",
    )
    add_h2(doc, "1.2 作品目标与评分导向自评")
    add_body(
        doc,
        "本作品按赛题评分项反向设计交付形态，并在每个评分项上设置可核验的证据。技术论文侧强调“问题-方法-实验-取舍-创新”的闭环论证；作品展示侧提供可播放的前后对比视频、源码包和一键复现脚本；创新创意侧不仅完成框架和后端优化，还深入到飞腾 CPU 运行时策略、视频内存路径、NCNN 源码热分支和 Decode-Aware DFL 自研路线；应用价值侧则面向国产 CPU 边缘视觉场景，强调无专用加速卡条件下的可部署、可维护和可审计。",
    )
    add_table(
        doc,
        "表1-1  赛题评分项与作品自评",
        ["评分项", "权重", "作品自评与证据"],
        [
            ["技术论文", "10", "章节结构覆盖背景、基线、优化机理、实验矩阵、负结果、创新总结和后续计划；关键数字均可回溯到 JSON/CSV。"],
            ["作品展示与功能完整性", "30", "提供飞腾端真实 PyTorch/NCNN 检测框对比视频、PPT、源码包、模型、复现脚本和演示操作清单。"],
            ["创新/创意", "40", "形成飞腾感知运行时搜索、YUV direct 视频链路、Winograd-N88 源码热分支和自研 Decode-Aware DFL 协同优化路线。"],
            ["应用价值", "20", "方案不依赖 CUDA/NPU，适合国产 CPU 边缘视频分析、工业巡检、园区监控和可控算力部署场景。"],
        ],
        [1.35, 0.65, 4.15],
    )
    add_body(
        doc,
        "从自评角度看，本作品已经超过“模型能在飞腾 CPU 上运行”的基础要求：一方面，默认路线在公开标准 COCO val2017 full 上保持接近 PyTorch 参考精度；另一方面，正式演示视频和 native tensor E2E 均显示数量级明确的吞吐提升；更重要的是，实验过程保留了未进入主线的候选路线和失败原因，使优化结论不是事后挑选，而是经过统一标准筛选得到。",
    )

    add_h1(doc, "2 基线系统与实验环境")
    add_h2(doc, "2.1 硬件平台")
    add_body(
        doc,
        "实验平台为 Phytium D3000 EN8-C，系统架构为 aarch64，逻辑核心数为 8。操作系统为 Kylin V10 SP1，内核版本为 5.4.18-116-generic。该平台代表典型国产 ARM 服务器/边缘 CPU 环境，具有多核并行、NEON SIMD 和较强的国产化适配需求。所有正式推理路径均在飞腾 CPU 上完成，不调用 CUDA 或外部专用 AI 加速卡。",
    )
    add_h2(doc, "2.2 软件环境与基线模型")
    add_table(
        doc,
        "表2-1  基线系统软硬件环境",
        ["项目", "配置"],
        [
            ["CPU", "Phytium D3000 EN8-C"],
            ["架构", "aarch64"],
            ["逻辑核心", "8"],
            ["操作系统", "Kylin V10 SP1"],
            ["Python", "3.8.10"],
            ["PyTorch", "2.4.1"],
            ["Ultralytics", "8.3.0"],
            ["基线模型", "YOLO11n PyTorch FP32"],
        ],
        [1.6, 4.55],
    )
    add_body(
        doc,
        f"基线模型选取 YOLO11n PyTorch FP32，用于代表主流模型在飞腾 CPU 上直接运行时的真实工程起点。基线单图总耗时为 {base_total} ms/image，其中模型推理耗时为 {base_infer} ms，平均吞吐约 {base_fps} FPS。后续优化始终围绕同一 YOLO11n 主线展开，重点比较推理后端、运行时策略、输入尺寸、视频链路和底层解码路径带来的系统收益。",
    )

    add_h1(doc, "3 高效推理优化技术方案与实现细节")
    add_h2(doc, "3.1 总体优化闭环")
    add_body(
        doc,
        "总体路线为：YOLO11n PyTorch FP32 基线 -> ONNX Runtime 静态图基线 -> NCNN FP32 轻量推理图[[FN_NCNN]] -> 飞腾感知 packing/layout/thread 策略 -> native tensor E2E 测试 -> 640 默认路线与 576 速度路线 -> Winograd-N88、YUV direct 和 Decode-Aware DFL 下一代升级路线。该闭环强调两点：第一，优化必须在飞腾 CPU 上以端到端口径成立；第二，每一条候选路线都要同时接受速度、精度、一致性和复现检查，而不是只展示单项 benchmark。",
    )
    add_body(
        doc,
        "为了保证优化结论可信，本文采用“速度、精度、一致性、可复现”四项验证：一是每个正式路线都记录平均延迟、FPS 和线程配置；二是使用 COCO val2017 full 作为公开精度主证据；三是对 NCNN/ORT/原始输出进行一致性或候选框保留检查；四是保留 JSON、CSV、脚本和报告索引，使关键结果能够回溯到原始实验文件。",
    )
    add_figure(doc, "results/figures/paper_refined/paper_01_overall_closed_loop.png", "图3-1  总体优化流程与四项验证", width_in=6.0)
    add_body(
        doc,
        "具体实现上，本文没有把优化写成若干互不关联的技巧，而是把端到端推理拆成三类可控对象：第一类是执行图与运行时，包括 ONNX/NCNN 图结构、packing layout、线程数和输入 shape；第二类是数据路径，包括固定 tensor 测试、真实视频读帧、预处理、画框与编码；第三类是模型尾部与底层热区，包括 DFL decode、NMS、Winograd 热分支和 fast-math 数学内核。每完成一类优化，都回到同一套验证流程中复测，确保局部收益不会被图级回退、数据搬运或精度损失抵消。",
    )
    add_h2(doc, "3.2 推理后端图优化")
    add_body(
        doc,
        "PyTorch eager 模式便于开发和验证，但在 CPU 端目标检测推理中会引入动态图调度、通用算子选择、Python 包装和内存分配开销。ONNX Runtime 将模型表达转为静态图，形成可复验的 CPU 部署基线；NCNN 面向端侧和 ARM/aarch64 CPU，提供轻量图执行、packing layout、多线程调度和较成熟的卷积/Winograd 路径。因此本文把后端图优化作为性能跃迁的第一层：先把模型从通用训练框架带到更适合 CPU 推理的执行图，再继续挖掘飞腾平台上的运行时和底层算子空间。",
    )
    add_body(
        doc,
        "这一层的实施动作包括三步。第一步，保持 YOLO11n 权重和输入尺寸不变，先导出 ONNX 静态图，用它确认 PyTorch 参考输出、图输入输出命名、后处理接口和 COCO 验证流程均可复现；第二步，把 ONNX 进一步转换为 NCNN param/bin，检查 Focus/Conv/C2PSA/Detect 等节点是否落到 NCNN 原生算子路径，避免出现不支持算子或额外回退；第三步，把模型输出统一收敛到同一套 decode/NMS 口径，使后续比较只反映后端执行效率和数据路径差异。这样设计的意义在于把“换框架”变成一个可审计的图级迁移过程，而不是把 PyTorch 与 NCNN 的差异直接说成最终优化。",
    )
    add_h2(doc, "3.3 飞腾感知 NCNN packing/layout/thread 策略")
    add_body(
        doc,
        "NCNN 的 packing layout 会改变张量在通道维度上的组织方式，使卷积、激活和逐点运算更容易利用 SIMD 宽度与缓存局部性。本文没有盲目采用默认线程数，而是把 packing、layout、线程数和输入 shape 作为飞腾相关设计变量，分别在视频 tensor 与 COCO real tensor 上复验。实验显示，video tensor 模型段从 49.5885 ms 降至 36.4679 ms，速度提升 1.3598 倍；COCO real tensor 复验从 49.4114 ms 降至 36.5598 ms，速度提升 1.3515 倍。该结果说明收益来自真实模型关键路径，而不是特定输入偶然性。",
    )
    add_body(
        doc,
        "在飞腾 D3000 EN8-C 上，运行时策略的关键不是单纯把线程数开到最大，而是让线程并行、pack 粒度和缓存访问之间保持平衡。本文围绕 NCNN 的 lightmode、num_threads、blob allocator、workspace allocator、packing layout 和 fixed-shape 导出进行组合筛选：若线程数过低，卷积主段无法吃满多核；若线程数过高，尾部 decode/NMS 与小张量算子会被同步和 cache 抖动拖慢；若 pack 布局和输入 shape 不匹配，则可能出现 layout 转换收益被搬运成本抵消。最终进入主线的配置不是单项最快配置，而是在 COCO real tensor、video tensor 和 native E2E 三个口径均稳定的折中点。",
    )
    add_h2(doc, "3.4 Native tensor E2E 测试")
    add_body(
        doc,
        "Python 视频流水线容易把解释器、数据搬运、画框和编码开销混入模型性能，使单项优化收益被噪声掩盖。为此本文构建 native tensor E2E 测试[[FN_NATIVE]]：先固定输入 tensor，再直接送入 C++/NCNN runner，统一统计推理、decode、NMS 和必要后处理路径。它的价值在于把评估对象从“某个 microbench 是否更快”提升为“整网关键路径是否真的更快”，并为后续源码级 Winograd 分支、tail decoder 和视频链路优化提供共同标尺。",
    )
    add_body(
        doc,
        "该测试的实现重点有三点。其一，输入端使用已保存的真实图像 tensor 或视频 tensor，避免把 OpenCV/FFmpeg 解码差异算入模型优化收益；其二，runner 内部按固定 warmup、固定迭代次数和固定线程配置输出平均耗时、p50/p95 和候选框统计，使结果既能看均值也能看抖动；其三，输出端记录 raw output、tail output、NMS 后框数和 JSON/CSV 索引，为后续 exact/tolerance 一致性检查提供依据。因此 native tensor E2E 测试不只是 benchmark 脚本，而是贯穿整篇论文的统一测量口径。凡是不能在这个口径下成立的优化，即使 microbench 看起来更快，也不会被纳入默认路线。",
    )
    add_h2(doc, "3.5 视频数据路径优化")
    add_body(
        doc,
        "真实作品展示面对的是视频，而不是单张图片循环。传统做法通常将视频解码为 BGR，再执行 RGB/CHW 转换、letterbox、归一化和 tensor 写入，期间存在多次格式转换和内存物化。本文探索 FFmpeg linked 读帧、YUV420p direct 预处理和 per-level tail 解码组合：在输入侧尽量减少 BGR 中间帧，在输出侧仅在需要画框编码时再物化显示帧。正式 output-video[[FN_VIDEO]] 口径包含绘制和编码，候选路径仍从 36.6881 ms/frame 降至 34.6322 ms/frame，取得 1.0594 倍端到端收益；在 no-output 上界口径下，速度提升达到 1.1906 倍。",
    )
    add_body(
        doc,
        "视频链路优化的实现并不是把视频逐帧拆成图片再调用推理接口，而是重新划分读帧、预处理和输出物化边界：读帧阶段尽量复用 FFmpeg 解码后的 YUV420p 平面；预处理阶段把缩放、letterbox、归一化和 CHW 写入合并到更短的数据通路；推理后仅在需要画框展示时才把检测结果映射回可编码图像。这样做的收益在真实 output-video 中会被绘制和编码开销稀释，因此 1.0594 倍不是夸张数字，却更能说明优化确实进入了作品展示链路。no-output 口径则用于估计视频输入侧和模型侧的上界收益，两者共同解释“演示视频为什么能明显快于 PyTorch 基线”。",
    )
    add_h2(doc, "3.6 源码级 Winograd-N88 热分支")
    add_body(
        doc,
        "为了体现底层算子深度，本文进一步进入 NCNN Winograd63 热分支，针对 blocked input-pack、pack8 输出路径和 TILE_N=88 schedule 进行源码级候选优化。该分支不是简单替换一个外部库函数，而是在 NCNN 源码树内调整具体卷积热路径，并通过 exact 输出一致性保护精度。实验中，全图 tensor E2E 口径从 36.2638 ms 降至 35.6807 ms，速度提升 1.0163 倍，并保持输出 exact 一致。这说明作品已经进入 kernel、tile、cache、allocator 与分支成本协同的优化空间，为后续完整 Winograd conv 融合、activation epilogue fusion 和 cache-aware tile auto-search 奠定基础。",
    )
    add_body(
        doc,
        "该方向的关键经验是：在成熟推理框架中，局部手写 kernel 很容易在 isolated microbench 中变快，却在整网 E2E 中被调度分支、packing 边界、allocator 行为和 cache 冲突抵消。因此本文没有把 Winograd-N88 描述为当前最大加速点，而是把它作为源码级热分支能力证明：一方面，它保持 exact 输出，说明底层修改没有破坏数值语义；另一方面，它已经触达 transform、GEMM tile、pack8 output 和 schedule 这些真正决定卷积性能的接口。后续若要获得更大收益，方向不应停留在单个 transform-to-BT fused pack，而应推进完整 Winograd conv 的 transform-GEMM-output store 融合和 tile 自动搜索。",
    )
    add_h2(doc, "3.7 模型结构与检测头协同探索")
    add_body(
        doc,
        "除运行时和底层算子外，本文还构建自研 Decode-Aware DFL 协同优化路线。该路线的核心不是简单压缩输出维度，而是把 per-level RegMax、Decode-aware centers、ONNX/NCNN 导出图和 native multi-level tail decoder 统一到同一套解码语义下，使训练时学习到的分布中心能够真实进入部署图，并由飞腾端 C++ tail decode 按相同中心完成解码。这相当于把优化边界从“模型外部推理框架”推进到“检测头结构-导出图-底层解码内核”的联合设计。",
    )
    add_body(
        doc,
        "该路线形成“训练-导出-底层解码”三层闭环：训练侧通过 center-aware DFL、Decode-Aware KD、bbox IoU 蒸馏、DFL distribution KL 和分类 logits 蒸馏恢复精度；导出侧验证自定义 centers 是否进入 ONNX/NCNN 计算图；部署侧通过 out0-vs-tail 一致性、COCO mAP 和飞腾 tensor/video E2E 测试共同验收。进一步地，AOR/AdvSIMD fast-math 被设计为 DFL batch exp、softmax 和 expectation 的底层数学内核储备。该分支当前不替代 640 默认交付路线，但它不是开放式试探，而是已经由一致性、精度恢复和飞腾端 E2E 收益共同验证的下一代主线升级方向：随着精度恢复继续推进，检测头输出压缩、tail decode 融合和 fast-math 将可以叠加到主线收益上。",
    )
    add_body(
        doc,
        "围绕该路线，本文已经完成三类实验闭环。第一类是结构参数化实验：比较 RegMax12、DecodeAware9、per-level RegMax、traincenters 和自动搜索 centers，确认 DFL 离散中心会直接影响解码误差与 COCO 精度；第二类是导出一致性实验：通过 CenterAwareExport、out0-vs-tail301 和 multi-level tail 对齐测试验证训练中心确实进入部署图，而不是只停留在训练脚本中；第三类是飞腾端底层实验：实现 native tail decoder、multi-level tail decoder 和 DFL fast-math microbench，验证自研检测头可以在飞腾端获得可测的 tail/video E2E 收益。换言之，Decode-Aware DFL 已经不是单独的模型结构尝试，而是一条连接训练、导出、C++ tail kernel 和飞腾端测试流程的协同优化路线。",
    )
    add_body(
        doc,
        "从阶段性数据看，traincenters 在 COCO val2017 full 上相对 linear0_11 提升 0.000663 mAP50 和 0.001222 mAP50-95；CenterAwareExport 后 out0/tail301 在 100 帧对齐测试中预测数为 236/236、匹配率 1.000000、Mean IoU 为 0.992776、类别不匹配数为 0；飞腾端 traincenters tail301 相对 out0 在 tensor 口径下由 27.5628 ms 降至 26.4437 ms，在 video 口径下由 38.5620 ms 降至 37.2636 ms。这些数字说明该路线不仅有结构想法，也已经通过精度、导出一致性和飞腾端 E2E 三类证据初步闭合。",
    )
    add_body(
        doc,
        "因此，继续沿 Decode-Aware DFL 推进具有明确的技术合理性。第一，YOLO 检测头的 DFL 解码本身是模型结构和后处理之间的交界处，改造它可以同时影响输出维度、解码计算量和部署图形态；第二，当前实验已经证明训练中心可以进入导出图并保持高一致性，说明优化没有停留在训练脚本层；第三，R7D2 与 native tail 的结果表明结构侧压缩能够转化为飞腾端 E2E 收益，AOR fast-math 又为 batch tail fusion 提供了数学热区加速基础。换言之，该方向的后续提升不是依赖单个偶然 benchmark，而是来自结构、导出和底层内核三个可叠加环节。",
    )
    add_figure(doc, "results/figures/paper_refined/paper_05_decodeaware_roadmap.png", "图3-2  自研 Decode-Aware DFL 协同优化路线", width_in=6.0)

    add_h1(doc, "4 实验设计与性能对比分析")
    add_h2(doc, "4.1 实验设计原则")
    add_body(
        doc,
        "实验设计遵循四条原则。第一，固定模型主线，全程使用 YOLO11n，避免模型替换导致的不公平加速。第二，使用公开标准数据集，精度主证据采用 COCO val2017 full[[FN_COCO]]，快速回归采用固定 subset。第三，区分测试口径，分别记录 PyTorch baseline、ORT 静态图、NCNN native tensor E2E、output-video 和 no-output 视频链路结果。第四，保留负结果，凡是未同时满足速度、精度和稳定性要求的路线均不进入主线。这样的设计使实验不是单次跑分，而是由公开精度、端到端性能、输出一致性和消融证据共同支撑。",
    )
    add_table(
        doc,
        "表4-1  实验口径与置信度设计",
        ["实验口径", "目的", "输出证据", "置信度作用"],
        [
            ["COCO val2017 full", "验证公开标准数据集精度", "mAP50、mAP50-95、P/R", "防止只展示小样本或演示视频"],
            ["Native tensor E2E", "剥离 Python/视频噪声", "ms/frame、FPS、线程数", "证明模型关键路径真实变快"],
            ["正式 output-video", "覆盖读帧、推理、画框、编码", "对比视频、JSON、CSV", "服务作品展示与现场答辩"],
            ["一致性测试", "比较 out0、tail、kernel 输出", "匹配率、IoU、exact/tolerance", "防止底层优化引入系统偏差"],
        ],
        [1.45, 1.75, 1.55, 1.55],
    )
    add_h2(doc, "4.2 主路线性能对比")
    add_table(
        doc,
        "表4-2  最终主路线与速度路线对比",
        ["路线", "mAP50", "mAP50-95", "ms/frame", "FPS", "定位"],
        [
            ["YOLO11n PyTorch FP32", "-", "0.3917", base_total, base_fps, "初始工程基线"],
            ["YOLO11n + NCNN FP32 + 640", acc.get("map50", "0.546427"), acc.get("map5095", "0.390315"), acc.get("native_ms_frame", "36.9476"), acc.get("native_fps", "27.0654"), "高精度默认路线"],
            ["YOLO11n + NCNN FP32 + 576", speed.get("map50", "0.531820"), speed.get("map5095", "0.378045"), speed.get("native_ms_frame", "28.6809"), speed.get("native_fps", "34.8664"), "速度优先候选"],
        ],
        [1.85, 0.78, 0.9, 0.75, 0.65, 1.22],
    )
    add_figure(doc, "results/figures/paper_refined/paper_02_route_tradeoff.png", "图4-1  主交付路线速度与精度权衡", width_in=5.45)
    add_body(
        doc,
        f"从表4-2可见，默认路线相对 PyTorch baseline 将单帧耗时从 {base_total} ms 降至 {acc.get('native_ms_frame', '36.9476')} ms，约提升 {main_speedup} 倍，并保持与 PyTorch COCO full 参考精度非常接近。速度路线进一步将耗时降至 {speed.get('native_ms_frame', '28.6809')} ms/frame，速度相对默认路线提升 1.2882 倍，但 mAP50-95 从 0.390315 降至 0.378045。因此本文将 640 路线作为默认交付，将 576 路线作为吞吐优先场景候选。",
    )
    add_body(
        doc,
        "Winograd-N88 被保留为源码级候选的原因不是它带来最大的 FPS 数字，而是它同时满足“源码级、输出 exact、可组合”的技术特征。该分支修改的是 NCNN runtime kernel 而非模型权重，因此其价值主要体现在底层算子探索和后续完整 Winograd conv 优化空间上。",
    )
    add_h2(doc, "4.3 单项优化贡献")
    add_table(
        doc,
        "表4-3  单项优化贡献矩阵",
        ["ID", "优化项", "耗时与收益", "结论"],
        [
            [
                {"A-real": "A1", "I-output": "I2"}.get(str(row.get("id", "")), row.get("id", "")),
                innovation_name_cn(row.get("name", "")),
                (
                    f"{row.get('baseline_ms')}->{row.get('optimized_ms')} ms；{row.get('speedup')}x"
                    if row.get("baseline_ms") and row.get("optimized_ms")
                    else f"{row.get('speedup')}x"
                ),
                short_decision(row.get("decision", "")),
            ]
            for row in innovations
        ],
        [0.55, 2.75, 1.75, 1.10],
        body_size=9.2,
        body_line_pt=12.0,
        header_size=9.8,
        header_line_pt=12.5,
    )
    add_figure(doc, "results/figures/paper_refined/paper_03_innovation_matrix.png", "图4-2  核心创新矩阵", width_in=6.0)
    add_body(
        doc,
        "单项优化中，飞腾感知 packing/layout/thread 是最稳定的主收益来源，直接作用于 YOLO11n 主耗时段；native tensor E2E 测试保证测量口径真实且可复现；视频链路优化证明真实 output-video 仍有收益；Winograd-N88 体现源码级 kernel 深度；Decode-Aware DFL、per-level tail 与 AOR fast-math 则构成后续继续突破的自研研究基础。图4-2将这些路线按收益和技术深度同时呈现，避免只按单一速度数字评价创新价值。",
    )
    add_h2(doc, "4.4 负结果与工程取舍")
    add_table(
        doc,
        "表4-4  未进入主线的消融路线",
        ["路线", "结果信号", "不进入主线原因"],
        [
            [row.get("name", ""), row.get("accuracy_signal", ""), failure_reason_cn(row.get("name", ""), row.get("failure_reason", ""))]
            for row in rejected
        ],
        [1.8, 2.0, 2.35],
    )
    add_figure(doc, "results/figures/paper_refined/paper_04_ablation_gate.png", "图4-3  负结果消融与筛选标准", width_in=6.0)
    add_body(
        doc,
        "负结果是本作品实验严谨性的组成部分。HardSwish 近似虽有局部速度收益，但 subset-500 mAP50 损失过大；FastSiLU-LUT512 激活误差较低，却未带来有效运行时收益；NCNN 全 INT8 和混合 INT8 小岛受量化/反量化开销、算子覆盖和候选框抑制影响，未同时满足速度和精度要求。上述路线被保留为消融证据，说明本文最终主线不是简单挑选最好看的单项数据，而是经过速度、精度、一致性和工程标准筛选。",
    )
    add_h2(doc, "4.5 Speed-Accuracy 权衡")
    add_body(
        doc,
        "Speed-Accuracy 权衡的核心结论是：默认交付优先选择精度稳定的 640 路线，吞吐优先场景可以展示 576 路线。与 640 默认路线相比，576 路线 mAP50 下降约 0.0146，mAP50-95 下降约 0.0123，但 native E2E 速度提升 1.2882 倍。对于比赛报告和答辩，本文明确将 640 作为主路线，576 作为速度候选，避免把吞吐优先路线误说成唯一最终方案。",
    )
    add_h2(doc, "4.6 自研 Decode-Aware DFL 路线证据")
    add_body(
        doc,
        "为体现技术深度，本文单独保留 Decode-Aware DFL 协同优化路线的阶段性证据。该路线当前暂不替代 640 默认交付路线，但已经具备作为下一代主线升级方向的证据基础：它回答的是如何让模型结构、导出图和飞腾端底层解码保持一致，并在未来进一步压缩检测头输出、降低 tail decode 成本、结合 QAT/KD 恢复精度。",
    )
    add_table(
        doc,
        "表4-5  Decode-Aware DFL 自研路线阶段性证据",
        ["层次", "关键设计", "实验信号", "当前结论"],
        [
            ["中心设计", "traincenters: 0,1,2,3,4,5,6,7,8,9,12,15", "COCO full mAP50-95 为 0.332643，比 linear0_11 提升 0.001222", "证明中心选择不是任意假设"],
            ["导出一致性", "CenterAwareExport + out0/tail301 测试", "匹配率 1.000000，Mean IoU 0.992776，Min IoU 0.968293，类别不匹配 0", "训练中心可进入部署流程"],
            ["飞腾端收益", "native tail decoder", "tensor 27.5628 -> 26.4437 ms，1.0423x；video 38.5620 -> 37.2636 ms，1.0348x", "具备进入 E2E 的可测收益"],
            ["精度恢复", "Decode-Aware KD v2", "RegMax10 COCO500 mAP50-95 从 0.338142 恢复到 0.363107", "蒸馏能显著恢复压缩检测头精度"],
            ["纯自研结构", "R7D2 Per-Level RegMax + Decode-Aware KD", "COCO full img672 mAP50 0.536601、mAP50-95 0.372034；tensor 1.1087x，video 1.0723x", "已形成训练-导出-飞腾端测试闭环"],
            ["数学内核", "AOR/AdvSIMD DFL fast-math", "AOR exp 4.6998x，sigmoid 2.0497x，DFL expectation 2.0202x；常规 E2E 最高约 1.0070x", "适合作为 batch tail kernel 储备"],
        ],
        [1.0, 1.95, 2.05, 1.25],
    )
    add_body(
        doc,
        "上述证据说明，该路线虽尚未达到替换默认 640 路线的交付标准，但已形成可持续推进且收益机制清晰的自研技术链条。它的提升空间来自三个已经被实验证明的来源：检测头结构压缩可以减少输出与解码负担，CenterAwareExport 保证训练语义能进入部署图，native tail 与 AOR fast-math 则提供飞腾端落地路径。后续通过更强 Decode-Aware KD、QAT、layer-wise centers 和 batch tail fusion 恢复 full COCO 精度后，该路线具备升级为下一代主线方案的明确条件。",
    )

    add_h1(doc, "5 创新点总结")
    add_body(
        doc,
        "本文将创新点分为两条主轴：一条是工程交付主轴，目标是在飞腾 CPU 上把 YOLO11n 从 PyTorch 低效基线推进到可展示、可复现、精度守恒的 NCNN 默认路线；另一条是自研升级主轴，目标是让模型结构、导出语义和底层解码内核协同设计。前者保证作品能稳定参赛交付，后者体现团队的原创性和下一阶段确定推进的突破空间。两条主轴由同一套 COCO 精度、native tensor E2E、一致性测试和负结果消融连接，避免创新点只停留在概念描述。",
    )
    add_h2(doc, "5.1 硬件感知部署策略搜索")
    add_body(
        doc,
        "第一项核心创新是把 packing、layout、thread、输入尺寸和 runner 口径视为面向飞腾 CPU 的硬件相关设计变量，而不是简单套用默认配置。作品通过视频 tensor、COCO real tensor 和 native E2E 三类证据交叉验证，使运行时策略从经验调参升级为可复现的硬件感知搜索方法。该方法直接支撑默认路线 5 倍以上的主收益，也具备迁移到其他国产 ARM CPU 模型部署任务的价值。",
    )
    add_body(
        doc,
        "这项创新的关键不在于某一个参数本身，而在于建立了“硬件特性-运行时配置-端到端收益”的筛选逻辑。飞腾 aarch64 CPU 具备多核并行、NEON SIMD 和层级缓存特征，但这些能力只有在张量布局、线程粒度和算子调度匹配时才能转化为推理吞吐。本文把 packing layout 是否启用、线程数选择、输入 shape 固定、allocator 行为和 native runner 口径放入同一矩阵，逐项排除看似更快但 E2E 不成立的组合，最终形成 640 高精度默认路线与 576 速度路线。相比“调一个线程数得到一个 FPS”，该方法更接近可复用的国产 ARM CPU 部署策略搜索框架。",
    )
    add_h2(doc, "5.2 视频数据路径直达")
    add_body(
        doc,
        "第二项创新是围绕真实视频展示路径优化数据流。作品没有把图片推理循环机械套到视频上，而是拆解读帧、预处理、推理、tail decode、画框和编码各环节，构建 YUV420p direct 与 per-level tail 组合路径。该路线的价值在于直接减少视频系统中的无效内存物化，让评审看到的不只是模型 benchmark，而是可播放、可解释、可量化的端到端展示优化。",
    )
    add_body(
        doc,
        "这项创新直接服务作品展示和实际应用。很多推理优化只在 tensor 或图片口径成立，一旦接入视频，就会被 BGR 中间帧、RGB/CHW 转换、画框和编码吞掉收益。本文把视频链路拆成“输入物化最小化、推理路径固定化、输出物化按需化”三步：输入侧尽量保留 YUV 平面，预处理侧合并缩放和归一化，输出侧只在演示需要时画框编码。正式 output-video 仍取得 1.0594 倍收益，no-output 上界达到 1.1906 倍，说明这不是孤立 kernel 优化，而是真实视频系统的数据路径优化。",
    )
    add_h2(doc, "5.3 源码级热分支探索")
    add_body(
        doc,
        "第三项创新是进入源码级热分支空间。Winograd-N88 分支证明团队已经从“使用推理框架”推进到“改造推理框架关键 kernel”的层级，涉及 NCNN Winograd63、tile schedule、pack8 输出、cache 局部性和分支成本。该分支在保持 exact 输出一致的前提下取得 tensor E2E 可测收益，为后续完整 Winograd conv、epilogue fusion 和自动 tile 搜索提供了实证入口。",
    )
    add_body(
        doc,
        "该创新的价值需要从技术深度而非单项倍数理解。成熟 NCNN 已经包含大量 ARM 优化，外部再手写一个 direct kernel 很难稳定超过原生路径；本文的做法是进入 isolated NCNN source tree，在 exact-shape microbench、输出一致性测试和 native E2E 测试之间反复验证，最终保留 Winograd-N88 这一小幅但真实的收益分支。它说明团队已经具备阅读、修改、编译和验证底层推理框架的能力，也明确识别出下一步应从完整 Winograd conv 融合、activation epilogue fusion 和 tile/cache auto-search 上继续突破。",
    )
    add_h2(doc, "5.4 自研 Decode-Aware DFL 协同优化路线")
    add_body(
        doc,
        "第四项创新是自研 Decode-Aware DFL 协同优化路线，也是本文最具技术延展性的方向。它把模型训练目标、DFL 离散中心、导出图、NCNN 部署和飞腾端 tail decode 纳入同一语义系统，目标是让模型结构本身更适合底层解码。相比普通剪枝、换尺寸或框架迁移，该路线拥有更深的自研属性：既能减少检测头输出和后处理成本，又能与 AArch64 fast-math、候选筛选、batch softmax 和 QAT/KD 精度恢复继续叠加，已经具备从“创新展示分支”升级为“下一代默认路线”的技术基础。",
    )
    add_body(
        doc,
        "这条路线的原创性体现在三个层面。第一，结构层面不是直接删除检测头输出，而是重新设计 DFL 的 RegMax 和中心分布，使压缩后的离散距离仍能表达目标框尺度；第二，训练层面引入 Decode-Aware KD、bbox IoU 蒸馏、DFL distribution KL 和分类 logits 蒸馏，让学生头在“部署解码后”的框语义上贴近老师模型；第三，部署层面通过 CenterAwareExport、multi-level native tail decoder 和 AOR/AdvSIMD fast-math，把训练时的中心语义继续传递到 ONNX/NCNN 和飞腾端 C++ 解码内核。也就是说，这不是单纯模型压缩，而是模型结构、导出图和底层 tail kernel 的协同设计。",
    )
    add_body(
        doc,
        "目前数据也体现出这条路线的边界、正确性和可兑现空间：训练中心进入导出图后没有造成一致性失控，out0/tail301 匹配率达到 1.000000，Mean IoU 达到 0.992776；multi-level/native tail 能把结构压缩转化为 3% 到 10% 量级的飞腾端 E2E 收益，其中 R7D2 img672 tensor 达到 1.1087x、video 达到 1.0723x；AOR fast-math 在 DFL expectation 数学热区达到 2.0202x。当前它暂不替代默认交付路线，是因为 full COCO 精度仍需继续恢复、fast-math 还需要 batch fusion 才能稳定释放 E2E 收益；但瓶颈已经明确，优化手段与收益来源也已经被实验定位，因此这是后续最应集中投入的结构级升级路线。",
    )
    add_h2(doc, "5.5 负结果消融与证据链")
    add_body(
        doc,
        "第五项创新是把负结果显式纳入实验记录。本文没有把 HardSwish 近似、FastSiLU-LUT512、全 INT8、混合 INT8 小岛、无训练消融和完整 C++ 视频 runner 这些失败路线简单删掉，而是保留其速度信号、精度信号和失败原因。这样做有两个作用：一是防止只展示“好看的局部 benchmark”，二是帮助评委理解最终路线为什么可信。对于比赛作品而言，负结果消融本身也是一种工程规范：它把优化从试错经验变成可审计流程，使最终主线具备速度、精度、一致性和可复现四重支撑。",
    )

    add_h1(doc, "6 应用前景与可复现性")
    add_h2(doc, "6.1 应用前景")
    add_body(
        doc,
        "本方案适合国产 CPU 边缘视觉场景，例如工业巡检、园区监控、低功耗视频分析和无专用加速卡的本地智能终端。由于默认路线不依赖 CUDA/NPU，部署栈以 Linux 用户态、NCNN、FFmpeg 和 C++/Python 脚本为主，具有较好的国产化适配、维护和审计价值。对于需要高精度的场景可使用 640 默认路线，对于更关注吞吐的场景可使用 576 速度路线，对于现场视频展示则使用 YUV direct 视频链路。",
    )
    add_h2(doc, "6.2 可复现性与提交材料")
    add_body(
        doc,
        "提交材料包括正式论文、演示 PPT、5-10 分钟演示视频、源码包、模型文件、复现实验脚本、结果 JSON/CSV 和演示操作清单。关键复现入口包括 PyTorch baseline runner、NCNN export、native tensor E2E benchmark、final evidence package 生成脚本和 live demo rehearsal 脚本。所有关键数字均能回溯到对应 JSON/CSV 文件，现场答辩时不依赖长时间重跑 full COCO。",
    )
    add_h2(doc, "6.3 下一步计划")
    add_body(
        doc,
        "下一阶段将以自研 Decode-Aware DFL 路线作为确定推进的升级主轴。第一步，继续做精度恢复，采用更强 Decode-Aware KD、QAT、class calibration、bbox calibration 和 layer-wise centers，使 R7D2/per-level RegMax 分支的 COCO full mAP50-95 继续逼近默认 YOLO11n。第二步，将 native multi-level tail decoder 与 AOR/AdvSIMD fast-math 做 batch fusion，把 microbench 中的 DFL expectation 收益转化为稳定 E2E 收益。第三步，沿 Winograd-N88 继续推进完整 Winograd conv 与 activation epilogue fusion，减少 transform、GEMM、output store 之间的中间写回。第四步，把 YUV direct 视频链路与自研 tail 统一到正式演示路径中，形成“结构更轻、解码更快、视频链路更短”的下一代主分支。该计划的核心判断是：默认路线已经满足当前交付要求，而下一轮较大幅度提升应来自模型结构、导出语义和底层算子协同，而不是继续做零散参数微调。",
    )

    add_h1(doc, "7 结论")
    add_body(
        doc,
        f"本文围绕飞腾 CPU 平台上的 YOLO11n 端到端高效推理，完成了从 PyTorch FP32 基线到 NCNN FP32 默认交付路线的完整优化闭环。基线耗时 {base_total} ms/image，最终默认路线耗时 {acc.get('native_ms_frame', '36.9476')} ms/frame，约提升 {main_speedup} 倍，同时 COCO full mAP50-95 保持在 0.390315。最终交付采用 640 高精度默认路线和 576 速度优先路线；Winograd-N88、YUV direct 视频链路和 Decode-Aware DFL 协同优化路线构成下一代升级储备。作品的主要贡献不只是把模型跑在飞腾 CPU 上，而是建立了一套从硬件感知运行时搜索、视频数据路径直达、源码级热分支、Decode-Aware DFL 自研结构到负结果消融的优化方法。其中 Decode-Aware DFL 已经显示出结构压缩、导出一致和飞腾端 tail 加速的可叠加收益，是后续把自研结构级创新并入主分支的重点方向。",
    )
    add_h2(doc, "参考资料")
    for ref in [
        "[1] Ultralytics. YOLO11 documentation and YOLO11n model release notes, https://docs.ultralytics.com/.",
        "[2] Lin T.-Y. et al. Microsoft COCO: Common Objects in Context. ECCV 2014.",
        "[3] Tencent. NCNN: a high-performance neural network inference framework optimized for mobile platforms, https://github.com/Tencent/ncnn.",
        "[4] Microsoft. ONNX Runtime documentation, https://onnxruntime.ai/.",
        "[5] ARM. ARM Optimized Routines and AdvSIMD math implementations, https://github.com/ARM-software/optimized-routines.",
        "[6] FFmpeg Project. FFmpeg multimedia framework documentation, https://ffmpeg.org/.",
        "[7] Phytium Developer Platform. Basic optimization and adapted software suite documentation, https://www.phytium.com.cn/developer/.",
        "[8] 本项目实验记录：COCO val2017 full 验证、native tensor E2E、Winograd-N88、YUV direct、Decode-Aware DFL 与正式视频对比 JSON/CSV。",
    ]:
        add_body(doc, ref, indent=False)

    doc.save(OUT_DOCX)
    insert_footnotes(
        OUT_DOCX,
        [
            ("[[FN_COCO]]", "COCO val2017 full 指公开 COCO 2017 验证集全量 5000 张图片，本作品用其作为最终公开标准数据集精度主证据。"),
            ("[[FN_NATIVE]]", "native tensor E2E 指在飞腾端使用固定输入 tensor 运行 NCNN native runner，统计推理、decode、NMS 等关键后处理路径的端到端耗时。"),
            ("[[FN_NCNN]]", "NCNN 是面向端侧与 ARM/aarch64 CPU 的轻量推理框架，本作品将其作为飞腾 CPU 深度优化的主要部署后端。"),
            ("[[FN_VIDEO]]", "output-video 指包含读帧、预处理、推理、后处理、画框和编码输出的正式视频演示口径；no-output 只用于分析数据链路上界。"),
        ],
    )
    return OUT_DOCX


if __name__ == "__main__":
    path = build()
    print(path)

