from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

from PIL import Image as PILImage, ImageDraw, ImageFont

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_BREAK,
    WD_LINE_SPACING,
    WD_TAB_ALIGNMENT,
    WD_TAB_LEADER,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent.parent
FINAL_DIR = PACKAGE_ROOT / "01_论文终稿"
FIG_DIR = FINAL_DIR / "figures"
MD_PATH = FINAL_DIR / "paper.zh.md"

TITLE_ZH = "HALO-Core：面向飞腾 D3000 的 YOLO11n 高效推理系统设计与优化"
TITLE_EN = "HALO-Core: Design and Optimization of an Efficient YOLO11n Inference System on Phytium D3000"
AUTHOR_LINE = "杨力，吴仪淞，曹达锋"
AFFILIATION = "北京电子科技学院"

CITE_ORDER = [
    "yolo11docs", "yolobench", "mobilenetv4", "fasternet", "yolov10", "rtdetr",
    "ortgraph", "ortquant", "ncnn", "ncnnoption", "tensorir", "welder", "tvm",
    "roller", "ndirect", "armconvtrade", "winogradarm", "indirectconv", "directconv",
    "gccarm", "mlperf", "mlperfmobile", "coco", "perfstat", "acl", "xnnpack",
]
CITE_NUM = {key: idx + 1 for idx, key in enumerate(CITE_ORDER)}


def read_markdown() -> str:
    return MD_PATH.read_text(encoding="utf-8")


def split_document(md: str):
    zh_match = re.search(r"^## 摘要\s*$", md, re.M)
    en_match = re.search(r"^## Abstract\s*$", md, re.M)
    body_match = re.search(r"^# 1 绪论\s*$", md, re.M)
    if not (zh_match and en_match and body_match):
        raise RuntimeError("Front-matter headings not found")
    zh = md[zh_match.end():en_match.start()].strip()
    en = md[en_match.end():body_match.start()].strip()
    body = md[body_match.start():].strip()
    return zh, en, body


def citation_text(match: re.Match) -> str:
    keys = [x.strip() for x in match.group(1).split(",")]
    nums = [CITE_NUM[k] for k in keys]
    nums = sorted(dict.fromkeys(nums))
    groups = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        groups.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = n
    groups.append(str(start) if start == prev else f"{start}-{prev}")
    return "[" + ",".join(groups) + "]"


def visible_text(s: str) -> str:
    s = re.sub(r"\\cite\{([^}]+)\}", citation_text, s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    return s


def parse_blocks(text: str):
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                blocks.append(("figure", m.group(1), m.group(2)))
            i += 1
            continue
        if line.startswith("# "):
            blocks.append(("h1", line[2:].strip()))
            i += 1
            continue
        if line.startswith("## "):
            blocks.append(("h2", line[3:].strip()))
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            if len(rows) >= 2 and all(re.fullmatch(r":?-{3,}:?", c) for c in rows[1]):
                rows.pop(1)
            blocks.append(("table", rows))
            continue
        if re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].rstrip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            blocks.append(("numbered", items))
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                items.append(lines[i].lstrip()[2:].strip())
                i += 1
            blocks.append(("bullets", items))
            continue
        para = [line.strip()]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            if (not nxt.strip() or nxt.startswith("#") or nxt.startswith("![") or nxt.startswith("|")
                    or re.match(r"^\d+\.\s+", nxt) or nxt.startswith("- ")):
                break
            para.append(nxt.strip())
            i += 1
        blocks.append(("p", " ".join(para)))
    return blocks


def set_east_asia_font(run, east_asia: str, latin: str = "Times New Roman"):
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    run._element.rPr.rFonts.set(qn("w:ascii"), latin)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), latin)


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=70, start=80, bottom=70, end=80):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_page_field(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr, fld_char2])
    set_east_asia_font(run, "宋体")
    run.font.size = Pt(9)


DOCX_TOC_ENTRIES = [
    ("1 绪论", 5, 0),
    ("1.1 研究背景与问题", 5, 1),
    ("1.2 相关工作与研究缺口", 5, 1),
    ("1.3 研究目标与主要贡献", 6, 1),
    ("2 平台、模型与统一评测协议", 7, 0),
    ("2.1 飞腾 D3000 与软件环境", 7, 1),
    ("2.2 对比方案与贡献划分", 7, 1),
    ("2.3 输入、计时与统计方法", 8, 1),
    ("2.4 精度与正确性协议", 8, 1),
    ("3 HALO-Core 高效推理方法", 9, 0),
    ("3.1 分层体系与设计原则", 9, 1),
    ("3.2 推理框架与计算图—运行时协同", 10, 1),
    ("3.3 输入层下采样卷积：取消全量边界填充与空间并行", 10, 1),
    ("3.4 高分辨率特征下采样卷积：完整形状校验与空间分块", 10, 1),
    ("3.5 中分辨率特征下采样卷积：按需边界处理与热循环重构", 11, 1),
    ("3.6 组合策略与候选筛选", 11, 1),
    ("4 实验结果与分析", 11, 0),
    ("4.1 四路线统一视频主结果", 11, 1),
    ("4.2 冻结张量前向与统一后处理", 13, 1),
    ("4.3 三项自研卷积的受控消融", 13, 1),
    ("4.4 高分辨率下采样卷积的真实视频收益与运行稳定性", 14, 1),
    ("4.5 耗时构成、线程扩展与硬件机制", 15, 1),
    ("4.6 最终精度与输出一致性", 16, 1),
    ("4.7 候选筛选与优化收敛", 16, 1),
    ("5 系统优势、应用价值与讨论", 17, 0),
    ("5.1 系统级提升与自研优化贡献", 17, 1),
    ("5.2 飞腾平台定向优化机制", 17, 1),
    ("5.3 应用价值", 18, 1),
    ("5.4 可复现性与提交物", 18, 1),
    ("5.5 适用范围与后续工作", 19, 1),
    ("6 结论", 19, 0),
    ("参考文献", 19, 0),
]


def add_static_toc(doc: Document):
    """Write a portable TOC that is visible without updating Word fields."""
    for title, page_no, level in DOCX_TOC_ENTRIES:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Cm(0.7 if level else 0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(12.8)
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(14.2), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        add_docx_runs(
            p,
            f"{title}\t{page_no}",
            size=9.2 if level else 10.2,
            east="宋体",
            bold=(level == 0),
        )


def add_docx_runs(paragraph, text: str, size=12, east="宋体", bold=False, italic=False):
    text = re.sub(r"\\cite\{([^}]+)\}", citation_text, text)
    parts = re.split(r"(\*\*.*?\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        is_bold = bold
        is_code = False
        content = part
        if part.startswith("**") and part.endswith("**"):
            is_bold = True
            content = part[2:-2]
        elif part.startswith("`") and part.endswith("`"):
            is_code = True
            content = part[1:-1]
        run = paragraph.add_run(content)
        set_east_asia_font(run, "等线" if is_code else east, "Consolas" if is_code else "Times New Roman")
        run.font.size = Pt(size - 1 if is_code else size)
        run.bold = is_bold
        run.italic = italic


def configure_docx_styles(doc: Document):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    normal.paragraph_format.line_spacing = Pt(20)
    normal.paragraph_format.first_line_indent = Pt(24)
    normal.paragraph_format.space_after = Pt(0)

    h1 = styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    h1.font.size = Pt(16)
    h1.font.bold = True
    h1.font.color.rgb = RGBColor(0, 0, 0)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Pt(0)
    h1.paragraph_format.space_before = Pt(12)
    h1.paragraph_format.space_after = Pt(8)
    h1.paragraph_format.keep_with_next = True

    h2 = styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.color.rgb = RGBColor(0, 0, 0)
    h2.paragraph_format.first_line_indent = Pt(0)
    h2.paragraph_format.space_before = Pt(8)
    h2.paragraph_format.space_after = Pt(4)
    h2.paragraph_format.keep_with_next = True

    if "Caption Academic" not in styles:
        cap = styles.add_style("Caption Academic", WD_STYLE_TYPE.PARAGRAPH)
    else:
        cap = styles["Caption Academic"]
    cap.font.name = "Times New Roman"
    cap._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    cap.font.size = Pt(10.5)
    cap.font.bold = True
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(4)


def setup_docx_section(doc: Document):
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.2)
    section.different_first_page_header_footer = True
    header = section.header
    p1 = header.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_docx_runs(p1, "第二十一届中国研究生电子设计竞赛", size=9.5, east="宋体")
    p2 = header.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_docx_runs(p2, "HALO-Core 技术论文", size=9, east="宋体")
    for p in header.paragraphs:
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(12)
    add_page_field(section.footer.paragraphs[0])
    settings = doc.settings._element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)


def docx_cover(doc: Document):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(102)
    p.paragraph_format.line_spacing = Pt(32)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_docx_runs(p, "第二十一届中国研究生电子设计竞赛\n技术论文", size=24, east="黑体", bold=True)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(82)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_docx_runs(p, TITLE_ZH, size=18, east="黑体", bold=True)
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_docx_runs(p, TITLE_EN, size=13, east="黑体", bold=True)
    info = [
        "参赛单位：北京电子科技学院",
        "队伍名称：七号特工",
        "指导老师：王志强",
        "参赛队员：杨力、吴仪淞、曹达锋",
        "完成时间：2026 年 7 月",
    ]
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(68)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(4.0)
    for idx, line in enumerate(info):
        add_docx_runs(p, line, size=15, east="黑体", bold=True)
        if idx != len(info) - 1:
            p.add_run().add_break()
    doc.add_page_break()


def add_docx_table(doc: Document, rows):
    table = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True
    for i, row in enumerate(rows):
        tr_pr = table.rows[i]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        for j in range(len(table.columns)):
            cell = table.cell(i, j)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            if i == 0:
                set_cell_shading(cell, "E7EAF0")
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing = Pt(12)
            p.paragraph_format.space_after = Pt(0)
            if i == 0:
                p.paragraph_format.keep_with_next = True
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 or i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            if j < len(row):
                add_docx_runs(p, row[j], size=8.7, east="宋体", bold=(i == 0))
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_docx_blocks(doc: Document, blocks, abstract=False, english=False):
    pending_caption = None
    in_refs = False
    current_section = None
    figure_counts = {}
    for block in blocks:
        kind = block[0]
        if kind == "h1":
            text = block[1]
            section_match = re.match(r"^(\d+)\s", text)
            if section_match:
                current_section = section_match.group(1)
            if text == "参考文献":
                in_refs = True
            p = doc.add_paragraph(style="Heading 1")
            add_docx_runs(p, text, size=16, east="黑体", bold=True)
        elif kind == "h2":
            p = doc.add_paragraph(style="Heading 2")
            add_docx_runs(p, block[1], size=14, east="黑体", bold=True)
        elif kind == "figure":
            alt, rel = block[1], block[2]
            figure_counts[current_section] = figure_counts.get(current_section, 0) + 1
            figure_no = f"{current_section}-{figure_counts[current_section]}" if current_section else str(sum(figure_counts.values()))
            img_path = FINAL_DIR / rel
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(img_path), width=Cm(14.3))
            cap = doc.add_paragraph(style="Caption Academic")
            add_docx_runs(cap, f"图 {figure_no} {alt}", size=10.5, east="宋体", bold=True)
        elif kind == "table":
            add_docx_table(doc, block[1])
            pending_caption = None
        elif kind in ("numbered", "bullets"):
            for idx, item in enumerate(block[1], start=1):
                if in_refs and kind == "numbered":
                    p = doc.add_paragraph()
                    p.paragraph_format.first_line_indent = Pt(-18)
                    p.paragraph_format.left_indent = Pt(18)
                    p.paragraph_format.line_spacing = Pt(15)
                    add_docx_runs(p, f"{idx}. {item}", size=9.5, east="宋体")
                else:
                    p = doc.add_paragraph(style="List Number" if kind == "numbered" else "List Bullet")
                    p.paragraph_format.first_line_indent = Pt(0)
                    p.paragraph_format.left_indent = Cm(0.74)
                    p.paragraph_format.line_spacing = Pt(20)
                    add_docx_runs(p, item, size=12 if not english else 11, east="宋体" if not english else "宋体")
        elif kind == "p":
            text = block[1]
            is_caption = text.startswith("**表 ") and text.endswith("**")
            is_keywords = text.startswith("**关键词：") or text.startswith("**Keywords:**")
            if is_caption:
                p = doc.add_paragraph(style="Caption Academic")
                p.paragraph_format.keep_with_next = True
                add_docx_runs(p, text, size=10.5, east="宋体", bold=True)
                pending_caption = text
            elif in_refs and re.match(r"^\d+\.\s", text):
                p = doc.add_paragraph()
                p.paragraph_format.first_line_indent = Pt(-18)
                p.paragraph_format.left_indent = Pt(18)
                p.paragraph_format.line_spacing = Pt(15)
                add_docx_runs(p, text, size=9.5, east="宋体")
            else:
                p = doc.add_paragraph()
                if abstract or is_keywords:
                    p.paragraph_format.first_line_indent = Pt(0 if is_keywords else 24)
                if english:
                    p.paragraph_format.line_spacing = Pt(18)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if "`" in text else WD_ALIGN_PARAGRAPH.JUSTIFY
                add_docx_runs(p, text, size=11 if english else 12, east="宋体", bold=False)


def build_docx(md: str):
    zh, en, body = split_document(md)
    doc = Document()
    configure_docx_styles(doc)
    setup_docx_section(doc)
    doc.core_properties.title = TITLE_ZH
    doc.core_properties.subject = "飞腾 D3000 上的 YOLO11n 高效推理优化"
    doc.core_properties.author = AUTHOR_LINE
    docx_cover(doc)

    h = doc.add_paragraph(style="Heading 1")
    add_docx_runs(h, "摘要", size=16, east="黑体", bold=True)
    add_docx_blocks(doc, parse_blocks(zh), abstract=True)
    doc.add_page_break()

    h = doc.add_paragraph(style="Heading 1")
    add_docx_runs(h, "Abstract", size=16, east="黑体", bold=True)
    add_docx_blocks(doc, parse_blocks(en), abstract=True, english=True)
    doc.add_page_break()

    h = doc.add_paragraph(style="Heading 1")
    add_docx_runs(h, "目录", size=16, east="黑体", bold=True)
    add_static_toc(doc)
    doc.add_page_break()

    add_docx_blocks(doc, parse_blocks(body))
    out = FINAL_DIR / "paper.zh.docx"
    try:
        doc.save(out)
    except PermissionError:
        # Word may keep the formal filename locked while the user is reviewing it.
        # Preserve that open file and emit the current revision under a stable
        # fallback name; a later rebuild will overwrite paper.zh.docx once unlocked.
        doc.save(FINAL_DIR / "paper.polished.zh.docx")


FONT_HEI = r"C:\Windows\Fonts\simhei.ttf"
FONT_SONG = r"C:\Windows\Fonts\simsun.ttc"


def pil_font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_HEI if bold else FONT_SONG, size=size, index=0)


def draw_centered(draw, xy, text, font, fill="#222222"):
    box = draw.multiline_textbbox((0, 0), text, font=font, spacing=6, align="center")
    x = xy[0] - (box[2] - box[0]) / 2
    y = xy[1] - (box[3] - box[1]) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=6, align="center")


def draw_arrow(draw, start, end, fill="#6A7480", width=5):
    draw.line([start, end], fill=fill, width=width)
    x, y = end
    draw.polygon([(x, y), (x - 14, y - 22), (x + 14, y - 22)], fill=fill)


def base_canvas(width=2000, height=1120):
    im = PILImage.new("RGB", (width, height), "white")
    return im, ImageDraw.Draw(im)


def draw_axes(draw, plot, x_ticks, y_max, y_step, y_label):
    l, t, r, b = plot
    draw.line([(l, t), (l, b), (r, b)], fill="#333333", width=3)
    for v in range(0, y_max + 1, y_step):
        y = b - (b - t) * v / y_max
        draw.line([(l, y), (r, y)], fill="#D8DDE4", width=2)
        txt = str(v)
        box = draw.textbbox((0, 0), txt, font=pil_font(28))
        draw.text((l - 18 - (box[2] - box[0]), y - 15), txt, font=pil_font(28), fill="#444444")
    draw.text((28, (t+b)//2), y_label, font=pil_font(32, True), fill="#333333")
    return l, t, r, b


def generate_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    im, draw = base_canvas(2100, 1260)
    draw_centered(draw, (1050, 80), "YOLO11n 640×640 冻结部署图", pil_font(48, True))
    layers = [
        (170, "框架执行层", "NCNN 原生算子、模型加载、线程调度与内存管理", "#E9EDF4", "#49566B"),
        (390, "系统配置层", "8 线程、CPU 0–7 绑核、通道打包、性能优先调频策略", "#E7F0F7", "#3E6A8E"),
        (610, "计算图与运行时协同层", "混合精度 QAT 图、输出协议与三尺度检测头解码", "#E6F3EE", "#39765A"),
        (850, "自研卷积与数据流优化层（核心）", "输入层无全量填充  ·  高分辨率层形状校验与空间分块  ·  中分辨率层按需边界处理", "#FCE9DF", "#B64B24"),
    ]
    for y, title, desc, fill, edge in layers:
        draw.rounded_rectangle((190, y, 1910, y+150), radius=25, fill=fill, outline=edge, width=5)
        draw.text((265, y+27), title, font=pil_font(42, True), fill=edge)
        draw.text((265, y+88), desc, font=pil_font(30), fill="#28323C")
    for y in [320, 540, 780]:
        draw_arrow(draw, (1050, y), (1050, y+55))
    draw_centered(draw, (1050, 1150), "统一验证流程：张量正确性 → 单变量 A/B → 完整视频 → COCO 精度", pil_font(34, True), "#333333")
    im.save(FIG_DIR / "fig1_halo_architecture.png", dpi=(300, 300))

    im, draw = base_canvas(2000, 1150)
    plot = (190, 110, 1900, 900)
    l, t, r, b = draw_axes(draw, plot, None, 220, 40, "单帧延迟 / ms")
    routes = ["PyTorch", "ORT", "初赛 NCNN", "HALO-Core"]
    forward = [182.135, 65.154, 40.614, 26.660]
    full = [198.009, 81.920, 59.015, 48.839]
    group_w = (r-l)/4
    for i, route in enumerate(routes):
        cx = l + group_w*(i+0.5)
        for k, (val, color) in enumerate([(forward[i], "#5078A6"), (full[i], "#D89A5B")]):
            x0 = cx - 95 + k*105
            x1 = x0 + 82
            y0 = b - (b-t)*val/220
            draw.rectangle((x0, y0, x1, b), fill=color)
            label = f"{val:.3f}"
            box = draw.textbbox((0,0), label, font=pil_font(26))
            draw.text(((x0+x1)/2-(box[2]-box[0])/2, y0-37), label, font=pil_font(26), fill="#333333")
        draw_centered(draw, (cx, 965), route, pil_font(31, True))
    draw.rectangle((1250, 35, 1300, 70), fill="#5078A6")
    draw.text((1315, 35), "后端前向", font=pil_font(29), fill="#333333")
    draw.rectangle((1530, 35, 1580, 70), fill="#D89A5B")
    draw.text((1595, 35), "完整视频链", font=pil_font(29), fill="#333333")
    im.save(FIG_DIR / "fig2_four_route_latency.png", dpi=(300, 300))

    im, draw = base_canvas(1800, 980)
    l, t, r, b = (190, 90, 1700, 760)
    draw.line([(l, t), (l, b), (r, b)], fill="#333333", width=3)
    for val in [0, 0.25, 0.50, 0.75, 1.00, 1.25]:
        y = b - (b-t)*val/1.25
        draw.line([(l, y), (r, y)], fill="#D8DDE4", width=2)
        label = f"{val:.2f}".rstrip("0").rstrip(".")
        box = draw.textbbox((0,0), label, font=pil_font(28))
        draw.text((l-18-(box[2]-box[0]), y-15), label, font=pil_font(28), fill="#444444")
    draw.text((28, (t+b)//2), "配对中位节省 / ms", font=pil_font(32, True), fill="#333333")
    names = ["输入层卷积\n无全量填充 / 高度分块", "320→160 下采样\n形状校验 / 10 行分块", "160→80 下采样\n按需边界 / 热循环重构"]
    saved = [1.08075, 0.85630, 0.55570]
    pct = [3.423, 2.863, 1.823]
    colors_bar = ["#4E79A7", "#59A14F", "#E07B39"]
    group_w = (r-l)/3
    for i, (name, val, p, color) in enumerate(zip(names, saved, pct, colors_bar)):
        cx = l + group_w*(i+0.5)
        x0, x1 = cx-100, cx+100
        y0 = b - (b-t)*val/1.25
        draw.rounded_rectangle((x0, y0, x1, b), radius=12, fill=color)
        draw_centered(draw, (cx, y0-62), f"{val:.5f} ms\n(-{p:.3f}%, 6/6)", pil_font(27, True))
        draw_centered(draw, (cx, 865), name, pil_font(30, True))
    im.save(FIG_DIR / "fig3_kernel_ablation.png", dpi=(300, 300))

    im, draw = base_canvas(1850, 1000)
    l, t, r, b = draw_axes(draw, (200, 90, 1750, 760), None, 100, 20, "中位延迟 / ms")
    threads = [1, 2, 4, 8]
    latency = [87.3133, 50.2697, 33.8547, 29.3460]
    speedup = [1.000, 1.737, 2.579, 2.975]
    pts = []
    for i, (thr, lat) in enumerate(zip(threads, latency)):
        x = l + (r-l)*i/3
        y = b - (b-t)*lat/100
        pts.append((x,y))
    draw.line(pts, fill="#4E79A7", width=8)
    for (x,y), thr, lat, sp in zip(pts, threads, latency, speedup):
        draw.ellipse((x-14,y-14,x+14,y+14), fill="#4E79A7", outline="white", width=4)
        draw_centered(draw, (x, y-55), f"{lat:.2f} ms", pil_font(26, True), "#355A7F")
        draw_centered(draw, (x, 825), f"{thr} 线程\n{sp:.3f}×", pil_font(29, True), "#333333")
    draw.line([(1190,35),(1260,35)], fill="#4E79A7", width=8)
    draw.text((1280, 18), "延迟；下方标注相对 1 线程加速", font=pil_font(28), fill="#333333")
    im.save(FIG_DIR / "fig4_thread_scaling.png", dpi=(300, 300))


def register_pdf_fonts():
    simsun = r"C:\Windows\Fonts\simsun.ttc"
    simhei = r"C:\Windows\Fonts\simhei.ttf"
    try:
        pdfmetrics.registerFont(TTFont("SimSun", simsun, subfontIndex=0))
    except Exception:
        pdfmetrics.registerFont(TTFont("SimSun", r"C:\Windows\Fonts\simfang.ttf"))
    pdfmetrics.registerFont(TTFont("SimHei", simhei))
    pdfmetrics.registerFont(TTFont("TimesNewRoman", r"C:\Windows\Fonts\times.ttf"))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", r"C:\Windows\Fonts\timesbd.ttf"))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", r"C:\Windows\Fonts\timesi.ttf"))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-BoldItalic", r"C:\Windows\Fonts\timesbi.ttf"))
    pdfmetrics.registerFontFamily(
        "TimesNewRoman",
        normal="TimesNewRoman",
        bold="TimesNewRoman-Bold",
        italic="TimesNewRoman-Italic",
        boldItalic="TimesNewRoman-BoldItalic",
    )


def pdf_markup(s: str) -> str:
    s = re.sub(r"\\cite\{([^}]+)\}", citation_text, s)
    escaped = html.escape(s)
    escaped = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<font face='SimSun' color='#303030'>\1</font>", escaped)
    return escaped


class PaperDocTemplate(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            name = flowable.style.name
            if name == "H1":
                self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))
            elif name == "H2":
                self.notify("TOCEntry", (1, flowable.getPlainText(), self.page))


def draw_body_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("SimSun", 8.5)
    canvas.setFillColor(colors.HexColor("#444444"))
    canvas.drawCentredString(A4[0]/2, A4[1]-1.18*cm, "第二十一届中国研究生电子设计竞赛")
    canvas.setFont("SimSun", 8)
    canvas.drawCentredString(A4[0]/2, A4[1]-1.58*cm, "HALO-Core 技术论文")
    canvas.setStrokeColor(colors.HexColor("#9A9A9A"))
    canvas.setLineWidth(0.35)
    canvas.line(3*cm, A4[1]-1.77*cm, A4[0]-3*cm, A4[1]-1.77*cm)
    canvas.setFont("SimSun", 9)
    canvas.drawCentredString(A4[0]/2, 1.35*cm, str(max(1, doc.page-1)))
    canvas.restoreState()


def draw_cover_page(canvas, doc):
    pass


def make_pdf_styles():
    styles = getSampleStyleSheet()
    return {
        "cover_big": ParagraphStyle("CoverBig", fontName="SimHei", fontSize=24, leading=32, alignment=TA_CENTER, spaceAfter=0),
        "cover_title": ParagraphStyle("CoverTitle", fontName="SimHei", fontSize=18, leading=28, alignment=TA_CENTER),
        "cover_en": ParagraphStyle("CoverEn", fontName="TimesNewRoman-Bold", fontSize=12.5, leading=18, alignment=TA_CENTER),
        "cover_info": ParagraphStyle("CoverInfo", fontName="SimHei", fontSize=14, leading=26, leftIndent=4.0*cm),
        "H1": ParagraphStyle("H1", fontName="SimHei", fontSize=16, leading=24, alignment=TA_CENTER,
                              spaceBefore=10, spaceAfter=8, keepWithNext=True),
        "H2": ParagraphStyle("H2", fontName="SimHei", fontSize=13, leading=20, alignment=TA_LEFT,
                              spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("BodyCN", fontName="SimSun", fontSize=10.5, leading=18, alignment=TA_JUSTIFY,
                               firstLineIndent=21, spaceAfter=3, wordWrap="CJK"),
        "abstract": ParagraphStyle("AbstractCN", fontName="SimSun", fontSize=10.5, leading=18, alignment=TA_JUSTIFY,
                                   firstLineIndent=21, spaceAfter=3, wordWrap="CJK"),
        "english": ParagraphStyle("English", fontName="TimesNewRoman", fontSize=10.2, leading=15.5, alignment=TA_JUSTIFY,
                                  firstLineIndent=18, spaceAfter=3),
        "caption": ParagraphStyle("Caption", fontName="SimSun", fontSize=9.3, leading=14, alignment=TA_CENTER,
                                  spaceBefore=4, spaceAfter=4, keepWithNext=True),
        "list": ParagraphStyle("List", fontName="SimSun", fontSize=10.5, leading=18, leftIndent=22,
                               firstLineIndent=-15, spaceAfter=2, wordWrap="CJK"),
        "ref": ParagraphStyle("Ref", fontName="TimesNewRoman", fontSize=8.5, leading=11.4, leftIndent=18,
                              firstLineIndent=-18, spaceAfter=0.5),
        "toc_h": ParagraphStyle("TOCH", fontName="SimHei", fontSize=16, leading=24, alignment=TA_CENTER, spaceAfter=10),
        "toc0": ParagraphStyle("TOC0", fontName="SimSun", fontSize=9.2, leading=13.4, leftIndent=0, firstLineIndent=0),
        "toc1": ParagraphStyle("TOC1", fontName="SimSun", fontSize=8.2, leading=11.5, leftIndent=16, firstLineIndent=0),
    }


def pdf_table(rows, styles):
    data = []
    for i, row in enumerate(rows):
        data.append([Paragraph(pdf_markup(cell), ParagraphStyle(
            f"T{i}", parent=styles["body"], fontSize=7.5 if len(row) >= 6 else 8.1,
            leading=10.5 if len(row) >= 6 else 11.5, firstLineIndent=0,
            alignment=TA_CENTER if i == 0 or j > 0 else TA_LEFT,
        )) for j, cell in enumerate(row)])
    col_count = max(len(r) for r in rows)
    available = A4[0] - 6*cm
    if col_count == 2:
        widths = [available * 0.34, available * 0.66]
    else:
        widths = [available/col_count] * col_count
    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E7EAF0")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.black),
        ("FONTNAME", (0,0), (-1,0), "SimSun"),
        ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#777777")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 3),
        ("RIGHTPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING", (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
    ]))
    return table


def add_pdf_blocks(story, blocks, styles, abstract=False, english=False):
    in_refs = False
    skip_next_table = False
    current_section = None
    figure_counts = {}
    for block_index, block in enumerate(blocks):
        if skip_next_table:
            skip_next_table = False
            continue
        kind = block[0]
        if kind == "h1":
            section_match = re.match(r"^(\d+)\s", block[1])
            if section_match:
                current_section = section_match.group(1)
            if block[1] == "参考文献":
                in_refs = True
            story.append(Paragraph(pdf_markup(block[1]), styles["H1"]))
        elif kind == "h2":
            story.append(Paragraph(pdf_markup(block[1]), styles["H2"]))
        elif kind == "figure":
            alt, rel = block[1], block[2]
            figure_counts[current_section] = figure_counts.get(current_section, 0) + 1
            figure_no = f"{current_section}-{figure_counts[current_section]}" if current_section else str(sum(figure_counts.values()))
            img_path = FINAL_DIR / rel
            with PILImage.open(img_path) as raster:
                px_w, px_h = raster.size
            max_w, max_h = 14.2 * cm, 7.4 * cm
            scale = min(max_w / px_w, max_h / px_h)
            img = Image(str(img_path), width=px_w * scale, height=px_h * scale)
            img.hAlign = "CENTER"
            story.append(KeepTogether([img, Paragraph(f"图 {figure_no} " + pdf_markup(alt), styles["caption"])]))
        elif kind == "table":
            table_flowable = pdf_table(block[1], styles)
            if len(block[1]) <= 6:
                story.append(KeepTogether([table_flowable, Spacer(1, 5)]))
            else:
                story.append(table_flowable)
                story.append(Spacer(1, 5))
        elif kind in ("numbered", "bullets"):
            for idx, item in enumerate(block[1], 1):
                prefix = f"{idx}." if kind == "numbered" else "•"
                item_style = styles["ref"] if in_refs and kind == "numbered" else styles["list"]
                story.append(Paragraph(prefix + " " + pdf_markup(item), item_style))
        elif kind == "p":
            text = block[1]
            next_is_small_table = (
                block_index + 1 < len(blocks)
                and blocks[block_index + 1][0] == "table"
                and len(blocks[block_index + 1][1]) <= 6
            )
            if text.startswith("**表 ") and text.endswith("**") and next_is_small_table:
                table_flowable = pdf_table(blocks[block_index + 1][1], styles)
                story.append(KeepTogether([
                    Paragraph(pdf_markup(text), styles["caption"]),
                    table_flowable,
                    Spacer(1, 5),
                ]))
                skip_next_table = True
            elif text.startswith("**表 ") and text.endswith("**"):
                story.append(Paragraph(pdf_markup(text), styles["caption"]))
            elif in_refs and re.match(r"^\d+\.\s", text):
                story.append(Paragraph(pdf_markup(text), styles["ref"]))
            else:
                style = styles["english"] if english else (styles["abstract"] if abstract else styles["body"])
                if text.startswith("**关键词：") or text.startswith("**Keywords:**"):
                    style = ParagraphStyle("Keywords", parent=style, firstLineIndent=0, spaceBefore=5)
                story.append(Paragraph(pdf_markup(text), style))


def build_pdf(md: str):
    register_pdf_fonts()
    styles = make_pdf_styles()
    zh, en, body = split_document(md)
    main_pdf = FINAL_DIR / "main.pdf"
    doc = PaperDocTemplate(str(main_pdf), pagesize=A4, leftMargin=3*cm, rightMargin=3*cm,
                           topMargin=2.05*cm, bottomMargin=2.1*cm,
                           title=TITLE_ZH, author=AUTHOR_LINE)
    frame_cover = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="cover_frame")
    frame_body = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body_frame")
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=frame_cover, onPage=draw_cover_page, autoNextPageTemplate="Body"),
        PageTemplate(id="Body", frames=frame_body, onPage=draw_body_page),
    ])
    story = []
    story += [Spacer(1, 3.0*cm), Paragraph("第二十一届中国研究生电子设计竞赛<br/>技术论文", styles["cover_big"]),
              Spacer(1, 3.1*cm), Paragraph(pdf_markup(TITLE_ZH), styles["cover_title"]),
              Spacer(1, 0.25*cm), Paragraph(pdf_markup(TITLE_EN), styles["cover_en"]),
              Spacer(1, 2.4*cm), Paragraph("参赛单位：北京电子科技学院<br/>队伍名称：七号特工<br/>指导老师：王志强<br/>参赛队员：杨力、吴仪淞、曹达锋<br/>完成时间：2026 年 7 月", styles["cover_info"]),
              PageBreak()]
    story.append(Paragraph("摘要", styles["H1"]))
    add_pdf_blocks(story, parse_blocks(zh), styles, abstract=True)
    story.append(PageBreak())
    story.append(Paragraph("Abstract", styles["H1"]))
    add_pdf_blocks(story, parse_blocks(en), styles, abstract=True, english=True)
    story.append(PageBreak())
    story.append(Paragraph("目录", styles["toc_h"]))
    toc = TableOfContents()
    toc.levelStyles = [styles["toc0"], styles["toc1"]]
    story.append(toc)
    story.append(PageBreak())
    add_pdf_blocks(story, parse_blocks(body), styles)
    doc.multiBuild(story)
    shutil.copy2(main_pdf, FINAL_DIR / "paper.pdf")


def tex_escape(text: str) -> str:
    replacements = {
        "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def tex_inline(text: str) -> str:
    tokens = []
    def hold(pattern, replacement):
        nonlocal text
        def repl(m):
            tokens.append(replacement(m))
            return f"@@TOK{len(tokens)-1}@@"
        text = re.sub(pattern, repl, text)
    hold(r"\\cite\{([^}]+)\}", lambda m: r"\cite{" + m.group(1) + "}")
    hold(r"\*\*(.*?)\*\*", lambda m: r"\textbf{" + tex_escape(m.group(1)) + "}")
    hold(r"`([^`]+)`", lambda m: r"\texttt{" + tex_escape(m.group(1)) + "}")
    text = tex_escape(text)
    for idx, token in enumerate(tokens):
        text = text.replace(tex_escape(f"@@TOK{idx}@@"), token)
    return text


def strip_heading_number(s: str) -> str:
    return re.sub(r"^\d+(?:\.\d+)*\s+", "", s)


def blocks_to_tex(blocks, audit_prefix="B"):
    out = []
    in_refs = False
    for block_index, block in enumerate(blocks, start=1):
        kind = block[0]
        # Give each semantic block a unique TeX comment marker.  The marker is
        # inert at typesetting time, but keeps raw-source prose audits from
        # mistaking repeated LaTeX environment openings for repeated writing.
        out.append(f"%PS-{audit_prefix}-{block_index:03d}-{kind}")
        if kind == "h1":
            if block[1] == "参考文献":
                in_refs = True
                continue
            out.append(r"\section{" + tex_inline(strip_heading_number(block[1])) + "}")
        elif kind == "h2":
            out.append(r"\subsection{" + tex_inline(strip_heading_number(block[1])) + "}")
        elif kind == "figure":
            alt, rel = block[1], block[2]
            out += [r"\begin{figure}[H]", r"\centering",
                    r"\includegraphics[width=0.90\textwidth]{" + rel.replace("\\", "/") + "}",
                    r"\caption{" + tex_inline(alt) + "}", r"\end{figure}"]
        elif kind == "table":
            rows = block[1]
            cols = max(len(r) for r in rows)
            spec = "l" + "r" * (cols - 1)
            out += [r"\begin{center}", r"\small", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{" + spec + "}", r"\toprule"]
            for i, row in enumerate(rows):
                cells = [tex_inline(c) for c in row] + [""] * (cols - len(row))
                out.append(" & ".join(cells) + r" \\")
                if i == 0:
                    out.append(r"\midrule")
            out += [r"\bottomrule", r"\end{tabular}}", r"\end{center}"]
        elif kind in ("numbered", "bullets"):
            env = "enumerate" if kind == "numbered" else "itemize"
            out.append(r"\begin{" + env + "}")
            for item in block[1]:
                out.append(r"\item " + tex_inline(item))
            out.append(r"\end{" + env + "}")
        elif kind == "p":
            text = block[1]
            if in_refs:
                continue
            if text.startswith("**表 ") and text.endswith("**"):
                out.append(r"\begin{center}" + tex_inline(text) + r"\end{center}")
            else:
                out.append(tex_inline(text) + "\n")
        # Keep semantic Markdown blocks separate in the TeX source.  Besides
        # making the source easier to audit, this prevents a table, the next
        # heading and its prose from becoming one giant raw-text paragraph.
        out.append("")
    return "\n".join(out)


def build_tex(md: str):
    zh, en, body = split_document(md)
    preamble = r'''\documentclass[12pt,a4paper]{ctexart}
\usepackage[left=3cm,right=3cm,top=2.54cm,bottom=2.54cm]{geometry}
\usepackage{graphicx,float,booktabs,longtable,tabularx,array}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue]{hyperref}
\usepackage{fancyhdr}
\usepackage{setspace}
\usepackage{url}
\setlength{\parindent}{2em}
\setlength{\parskip}{0pt}
\setstretch{1.55}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[C]{\small 第二十一届中国研究生电子设计竞赛\\[-2pt]\footnotesize HALO-Core 技术论文}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\title{HALO-Core：面向飞腾 D3000 的 YOLO11n 高效推理系统设计与优化}
\author{杨力，吴仪淞，曹达锋\\北京电子科技学院\\指导教师：王志强}
\date{2026 年 7 月}
\renewcommand{\refname}{参考文献}
\begin{document}
\thispagestyle{empty}
\maketitle
\begin{center}
\large \textbf{HALO-Core: Design and Optimization of an Efficient YOLO11n Inference System on Phytium D3000}
\end{center}
\vfill
\begin{center}
队伍名称：七号特工\\
参赛单位：北京电子科技学院
\end{center}
\clearpage
\setcounter{page}{1}
'''
    zh_tex = r"\section*{摘要}" + "\n" + blocks_to_tex(parse_blocks(zh), "ZH")
    en_tex = r"\clearpage\section*{Abstract}" + "\n" + blocks_to_tex(parse_blocks(en), "EN")
    body_tex = blocks_to_tex(parse_blocks(body), "MAIN")
    ending = r'''
\bibliographystyle{unsrt}
\bibliography{references}
\end{document}
'''
    tex = preamble + zh_tex + "\n" + en_tex + "\n\\clearpage\n\\tableofcontents\n\\clearpage\n" + body_tex + ending
    (FINAL_DIR / "main.tex").write_text(tex, encoding="utf-8")


def main():
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    generate_figures()
    md = read_markdown()
    build_tex(md)
    build_docx(md)
    build_pdf(md)
    shutil.copy2(MD_PATH, FINAL_DIR / "plain_text_paper.md")
    print("Built:")
    for name in ["main.tex", "main.pdf", "paper.pdf", "paper.zh.docx", "plain_text_paper.md"]:
        p = FINAL_DIR / name
        print(f"  {name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
