from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "figures" / "paper_refined"

W, H = 1800, 1080
BG = "#F7F8FA"
HEADER = "#EEF3F8"
INK = "#162033"
MUTED = "#64748B"
LINE = "#D7DEE8"
CARD = "#FFFFFF"
BLUE = "#2563EB"
TEAL = "#0F766E"
GREEN = "#16A34A"
AMBER = "#D97706"
RED = "#DC2626"
VIOLET = "#7C3AED"
CYAN = "#0891B2"


def read_json(rel: str) -> dict[str, Any]:
    try:
        return json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    paths = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for item in paths:
        path = Path(item)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def bbox(d: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
    box = d.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def tokens(text: str) -> list[str]:
    out: list[str] = []
    for part in re.findall(r"[A-Za-z0-9_.:/+\-]+|\s+|.", text):
        if part == "\n":
            out.append(part)
        elif part.isspace():
            out.append(" ")
        else:
            out.append(part)
    return out


def wrap_pixels(d: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        current = ""
        for tok in tokens(para):
            if tok == "\n":
                continue
            if tok == " ":
                if current and not current.endswith(" "):
                    current += " "
                continue
            trial = current + tok if current else tok.lstrip()
            if not trial.strip():
                continue
            measure = trial.rstrip()
            if bbox(d, measure, fnt)[0] <= max_w:
                current = trial
                continue
            if current:
                lines.append(current.rstrip())
                current = tok.lstrip()
            else:
                current = tok.lstrip()
            while current and bbox(d, current, fnt)[0] > max_w:
                cut = max(1, len(current) - 1)
                while cut > 1 and bbox(d, current[:cut], fnt)[0] > max_w:
                    cut -= 1
                lines.append(current[:cut])
                current = current[cut:]
        if current:
            lines.append(current.rstrip())
    return lines or [""]


def fit_lines(
    d: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    max_h: int,
    max_size: int,
    min_size: int = 14,
    bold: bool = False,
    line_gap: int = 5,
) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
    for size in range(max_size, min_size - 1, -1):
        fnt = font(size, bold)
        lines = wrap_pixels(d, text, fnt, max_w)
        total_h = len(lines) * size + max(0, len(lines) - 1) * line_gap
        if total_h <= max_h and all(bbox(d, line, fnt)[0] <= max_w for line in lines):
            return fnt, lines, line_gap
    fnt = font(min_size, bold)
    lines = wrap_pixels(d, text, fnt, max_w)
    max_lines = max(1, max_h // (min_size + line_gap))
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines:
            lines[-1] = lines[-1].rstrip("。；，,; ") + "..."
    return fnt, lines, line_gap


def draw_fit_text(
    d: ImageDraw.ImageDraw,
    box_xy: tuple[int, int, int, int],
    text: str,
    max_size: int,
    fill: str = INK,
    bold: bool = False,
    min_size: int = 14,
    line_gap: int = 5,
    align: str = "left",
    valign: str = "top",
) -> None:
    x1, y1, x2, y2 = box_xy
    fnt, lines, gap = fit_lines(d, text, x2 - x1, y2 - y1, max_size, min_size, bold, line_gap)
    total_h = len(lines) * fnt.size + max(0, len(lines) - 1) * gap
    y = y1 if valign == "top" else y1 + max(0, (y2 - y1 - total_h) // 2)
    for line in lines:
        tw, _ = bbox(d, line, fnt)
        if align == "center":
            x = x1 + (x2 - x1 - tw) // 2
        elif align == "right":
            x = x2 - tw
        else:
            x = x1
        d.text((x, y), line, font=fnt, fill=fill)
        y += fnt.size + gap


def canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 145), fill=HEADER)
    draw_fit_text(d, (70, 34, 1700, 94), title, 48, INK, True, min_size=36)
    if subtitle:
        draw_fit_text(d, (72, 99, 1720, 128), subtitle, 21, MUTED, False, min_size=15)
    return img, d


def rounded(d: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], fill: str = CARD, outline: str = LINE, radius: int = 24, width: int = 2) -> None:
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def arrow(d: ImageDraw.ImageDraw, p1: tuple[int, int], p2: tuple[int, int], color: str = "#9AA8BA", width: int = 4) -> None:
    x1, y1 = p1
    x2, y2 = p2
    d.line((x1, y1, x2, y2), fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    size = 14
    pts = [
        (x2, y2),
        (x2 - size * math.cos(ang - 0.48), y2 - size * math.sin(ang - 0.48)),
        (x2 - size * math.cos(ang + 0.48), y2 - size * math.sin(ang + 0.48)),
    ]
    d.polygon(pts, fill=color)


def metric_values() -> dict[str, float]:
    baseline = read_json("results/json/model_select_yolo11n_pytorch.json")
    profiles = read_json("results/json/final_route_profiles.json")
    demo = read_json("results/json/open_video_hanoi_baseline_vs_ncnn640_timesync.json")
    prof = {p.get("name"): p for p in profiles.get("profiles", [])}
    acc = prof.get("accuracy_profile", {})
    speed = prof.get("speed_profile", {})
    return {
        "base_ms": float(baseline.get("total_ms", {}).get("mean", 203.47)),
        "base_fps": float(baseline.get("fps_mean", 4.91)),
        "acc_ms": float(acc.get("native_total_ms", 36.9476)),
        "acc_fps": float(acc.get("native_fps", 27.0654)),
        "acc_map": float(acc.get("map5095", 0.390315)),
        "speed_ms": float(speed.get("native_total_ms", 28.6809)),
        "speed_fps": float(speed.get("native_fps", 34.8664)),
        "speed_map": float(speed.get("map5095", 0.378045)),
        "demo_speedup": float(demo.get("speedup_ms_ratio", 6.6539)),
    }


def draw_stage_card(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, idx: int, title: str, body: str, color: str) -> None:
    rounded(d, (x, y, x + w, y + h), fill=CARD, outline="#D6DFEA", radius=24)
    d.ellipse((x + 24, y + 24, x + 78, y + 78), fill=color)
    draw_fit_text(d, (x + 38, y + 31, x + 64, y + 68), str(idx), 29, "white", True, min_size=20, align="center")
    draw_fit_text(d, (x + 92, y + 24, x + w - 24, y + 80), title, 29, INK, True, min_size=20)
    draw_fit_text(d, (x + 28, y + 98, x + w - 28, y + h - 26), body, 20, MUTED, False, min_size=15, line_gap=4)


def figure_closed_loop() -> Path:
    v = metric_values()
    img, d = canvas(
        "总体优化流程：从基线到交付，再到下一代升级",
        "同一 YOLO11n 主线，所有结论都经过速度、精度、一致性、可复现四项验证",
    )
    stages = [
        ("基线", "YOLO11n PyTorch FP32\n直接 CPU 推理\n建立真实起点", BLUE),
        ("后端图优化", "ONNX / NCNN 静态图\n轻量运行时\n降低框架开销", TEAL),
        ("飞腾运行时", "packing / layout / threads\n匹配 aarch64 多核与缓存", GREEN),
        ("Native E2E", "固定 tensor 直入 runner\n剥离 Python 噪声\n定位关键路径", CYAN),
        ("公开精度验证", "COCO val2017 full\nmAP50-95 / P / R\n防止只快不准", AMBER),
        ("视频演示验证", "真实视频读帧-推理-画框-编码\n验证端到端收益", VIOLET),
        ("主线与升级", "640 高精度默认\n576 速度档\nDecode-Aware 下一代升级", RED),
    ]
    w, h = 350, 190
    pos = [(90, 215), (515, 215), (940, 215), (1365, 215), (1135, 500), (710, 500), (285, 500)]
    for i, (title, body, color) in enumerate(stages):
        draw_stage_card(d, pos[i][0], pos[i][1], w, h, i + 1, title, body, color)
        if i < len(stages) - 1:
            x, y = pos[i]
            nx, ny = pos[i + 1]
            if i < 3:
                arrow(d, (x + w + 18, y + h // 2), (nx - 18, ny + h // 2))
            elif i == 3:
                arrow(d, (x + w // 2, y + h + 20), (nx + w // 2, ny - 18))
            else:
                arrow(d, (x - 18, y + h // 2), (nx + w + 18, ny + h // 2))

    gates = [
        ("速度", f"{v['base_ms']:.1f} -> {v['acc_ms']:.2f} ms\n默认路线 {v['base_ms']/v['acc_ms']:.2f}x", BLUE),
        ("精度", f"COCO full mAP50-95\n默认 {v['acc_map']:.4f}", GREEN),
        ("一致性", "out0 / tail / kernel\nexact 或容差验证", AMBER),
        ("复现", "脚本 + JSON + CSV\n飞腾端可重跑", VIOLET),
    ]
    for i, (title, body, color) in enumerate(gates):
        x, y = 125 + i * 420, 775
        rounded(d, (x, y, x + 330, y + 150), fill=CARD, outline="#C9D5E5", radius=26)
        draw_fit_text(d, (x + 28, y + 26, x + 300, y + 68), title, 32, color, True, min_size=24)
        draw_fit_text(d, (x + 28, y + 78, x + 300, y + 132), body, 24, INK, False, min_size=18)

    draw_fit_text(
        d,
        (72, 994, 1720, 1042),
        f"正式视频演示：PyTorch 3.60 FPS -> NCNN 23.95 FPS，墙钟同步对比约 {v['demo_speedup']:.2f}x",
        30,
        INK,
        True,
        min_size=22,
    )
    path = OUT / "paper_01_overall_closed_loop.png"
    img.save(path, quality=95)
    return path


def figure_route_tradeoff() -> Path:
    v = metric_values()
    img, d = canvas("主交付路线：速度提升与精度守恒", "640 路线作为高精度默认，576 路线作为吞吐优先候选")
    chart = (130, 235, 1040, 840)
    max_ms = 300
    d.line((chart[0], chart[3], chart[2], chart[3]), fill="#C9D5E5", width=3)
    d.line((chart[0], chart[1], chart[0], chart[3]), fill="#C9D5E5", width=3)
    for tick in [0, 50, 100, 150, 200, 250, 300]:
        y = chart[3] - tick / max_ms * (chart[3] - chart[1])
        d.line((chart[0], y, chart[2], y), fill="#E5EAF1", width=1)
        draw_fit_text(d, (chart[0] - 72, int(y - 13), chart[0] - 12, int(y + 13)), str(tick), 16, MUTED, False, align="right", valign="center")
    draw_fit_text(d, (96, 194, 365, 228), "延迟 ms/frame", 22, MUTED, False)

    routes = [
        ("PyTorch FP32\n基线", v["base_ms"], 0.3917, BLUE),
        ("NCNN FP32\n640 默认", v["acc_ms"], v["acc_map"], GREEN),
        ("NCNN FP32\n576 速度档", v["speed_ms"], v["speed_map"], VIOLET),
    ]
    for i, (name, ms, mapv, color) in enumerate(routes):
        x = 230 + i * 285
        bw = 145
        bh = ms / max_ms * (chart[3] - chart[1])
        d.rounded_rectangle((x, chart[3] - bh, x + bw, chart[3]), radius=18, fill=color)
        draw_fit_text(d, (x - 35, int(chart[3] - bh - 64), x + bw + 35, int(chart[3] - bh - 8)), f"{ms:.2f} ms\nmAP {mapv:.4f}", 26, color, True, min_size=15, align="center")
        draw_fit_text(d, (x - 42, chart[3] + 28, x + bw + 42, chart[3] + 88), name, 20, INK, False, min_size=15, align="center")

    cards = [
        ("默认路线提升", f"{v['base_ms']/v['acc_ms']:.2f}x", "相对 PyTorch 基线", GREEN),
        ("速度路线提升", f"{v['acc_ms']/v['speed_ms']:.2f}x", "相对 640 默认路线", VIOLET),
        ("精度损失", f"{v['acc_map']-v['speed_map']:.4f}", "576 相对 640 的 mAP50-95", AMBER),
    ]
    for i, (title, num, sub, color) in enumerate(cards):
        x, y = 1120, 250 + i * 205
        rounded(d, (x, y, 1680, y + 155), fill=CARD, outline="#D5DEE9", radius=26)
        draw_fit_text(d, (x + 34, y + 24, x + 526, y + 58), title, 28, INK, True, min_size=21)
        draw_fit_text(d, (x + 34, y + 72, x + 178, y + 116), num, 38, color, True, min_size=30)
        draw_fit_text(d, (x + 190, y + 78, x + 520, y + 116), sub, 24, MUTED, False, min_size=17)
    path = OUT / "paper_02_route_tradeoff.png"
    img.save(path, quality=95)
    return path


def figure_innovation_matrix() -> Path:
    img, d = canvas("核心创新矩阵：工程主线与自研升级并行推进", "横向展示收益，纵向展示技术深度；不把单项数字孤立解读")
    plot = (150, 240, 1180, 840)
    d.line((plot[0], plot[3], plot[2], plot[3]), fill="#C9D5E5", width=3)
    d.line((plot[0], plot[1], plot[0], plot[3]), fill="#C9D5E5", width=3)
    for tick in [1.0, 1.1, 1.2, 1.3, 1.4]:
        x = plot[0] + (tick - 1.0) / 0.42 * (plot[2] - plot[0])
        d.line((x, plot[1], x, plot[3] + 8), fill="#E5EAF1", width=1)
        draw_fit_text(d, (int(x - 32), plot[3] + 14, int(x + 32), plot[3] + 38), f"{tick:.1f}x", 16, MUTED, align="center")
    for depth in range(1, 6):
        y = plot[3] - (depth - 1) / 4 * (plot[3] - plot[1])
        d.line((plot[0] - 8, y, plot[2], y), fill="#E5EAF1", width=1)
        draw_fit_text(d, (plot[0] - 62, int(y - 12), plot[0] - 18, int(y + 12)), str(depth), 16, MUTED, align="right")
    draw_fit_text(d, (390, 888, 850, 930), "实测或阶段性速度收益", 24, MUTED, False, align="center")
    draw_fit_text(d, (40, 505, 135, 555), "技术深度", 24, MUTED, False, align="center")

    points = [
        ("A", "packing/layout\n主收益来源", 1.36, 3.0, GREEN, (28, -34)),
        ("G", "576 导出\n速度档", 1.288, 2.0, VIOLET, (58, -18)),
        ("I", "YUV direct\n视频链路", 1.1906, 3.0, CYAN, (58, -26)),
        ("H", "Winograd-N88\nkernel 级", 1.0163, 4.0, AMBER, (58, -16)),
        ("D3", "Decode-Aware DFL\n结构 + tail + fast-math", 1.07, 5.0, RED, (72, -40)),
    ]
    for label, text, speed, depth, color, offset in points:
        x = plot[0] + (speed - 1.0) / 0.42 * (plot[2] - plot[0])
        y = plot[3] - (depth - 1) / 4 * (plot[3] - plot[1])
        r = 46 if label != "D3" else 58
        d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline="white", width=5)
        draw_fit_text(d, (int(x - r), int(y - 23), int(x + r), int(y + 23)), label, 30, "white", True, align="center", valign="center")
        if label == "A":
            box = (int(x - 76), int(y + 58), int(x + 235), int(y + 122))
        elif label == "I":
            box = (int(x + 58), int(y - 64), int(x + 318), int(y - 6))
        elif label == "G":
            box = (int(x + 58), int(y - 28), int(x + 260), int(y + 50))
        elif label == "H":
            box = (int(x + 58), int(y - 20), int(x + 328), int(y + 58))
        elif label == "D3":
            box = (int(x + 72), int(y - 46), int(x + 430), int(y + 42))
        else:
            tx, ty = int(x + offset[0]), int(y + offset[1])
            box = (tx, ty, tx + 250, ty + 88)
        draw_fit_text(d, box, text, 20, INK, False, min_size=14)

    rounded(d, (1250, 245, 1690, 825), fill=CARD, outline="#D5DEE9", radius=28)
    draw_fit_text(d, (1290, 280, 1648, 318), "读图方式", 28, INK, True)
    notes = [
        ("主线", "A/G/I 直接服务交付性能，数字可进入正式报告。"),
        ("源码探索", "H 证明已进入 NCNN kernel/tile/cache 路径。"),
        ("升级方向", "Decode-Aware DFL 的价值在于训练、导出、底层 tail 一致。"),
        ("下一步", "KD/QAT + layer-wise centers + AOR batch tail fusion。"),
    ]
    y = 350
    for title, desc in notes:
        draw_fit_text(d, (1290, y, 1360, y + 34), title, 22, BLUE, False)
        draw_fit_text(d, (1370, y, 1645, y + 74), desc, 19, INK, False, min_size=14)
        y += 118
    path = OUT / "paper_03_innovation_matrix.png"
    img.save(path, quality=95)
    return path


def figure_ablation_gate() -> Path:
    evidence = read_json("results/json/final_evidence_package.json")
    rejected = evidence.get("rejected", [])
    cn = {
        "HardSwish Conv-SiLU approximation": ("HardSwish 近似", "速度 1.0928x；mAP50 下降 0.0827", "有速度信号，但精度损失过大。"),
        "FastSiLU-LUT512 fused activation": ("FastSiLU-LUT512", "速度 1.0001x；p99 误差很低", "误差低但几乎无端到端收益。"),
        "Full NCNN INT8": ("全 INT8", "速度 0.8750x；候选 9.21 -> 0.91", "速度和候选框数量均不达标。"),
        "Protected mixed-INT8 islands": ("混合 INT8 小岛", "速度 0.9492x；候选保留正常", "Q/DQ 开销吞掉图级收益。"),
        "Attention/C2PSA no-training ablation": ("注意力无训练消融", "速度 1.0122x；候选保留不足", "无训练消融风险过高。"),
        "Native full-video C++ runner": ("完整 C++ 视频 runner", "速度 0.9029x；p95 约 51.97 ms", "I/O 与预处理抵消收益。"),
    }
    img, d = canvas("负结果消融：用统一标准保护主线可信度", "失败路线不是噪声，而是证明我们按速度、精度、稳定性做了严格筛选")
    gates = [("速度标准", "必须快于基线", BLUE), ("精度标准", "COCO/subset 不明显掉点", GREEN), ("一致性标准", "候选框和 out0 无系统偏差", AMBER), ("工程标准", "端到端收益能落地", VIOLET)]
    for i, (title, sub, color) in enumerate(gates):
        x, y = 120 + i * 410, 205
        rounded(d, (x, y, x + 335, y + 118), fill=CARD, outline="#CBD5E1", radius=22)
        draw_fit_text(d, (x + 28, y + 22, x + 305, y + 58), title, 28, color, True)
        draw_fit_text(d, (x + 28, y + 66, x + 305, y + 100), sub, 18, MUTED, False)
        if i < len(gates) - 1:
            arrow(d, (x + 345, y + 60), (x + 395, y + 60), color="#B6C2D1")
    for idx, row in enumerate(rejected[:6]):
        x = 100 if idx < 3 else 950
        y = 390 + (idx % 3) * 180
        title, signal, reason = cn.get(row.get("name", ""), (str(row.get("name", "")), str(row.get("accuracy_signal", "")), str(row.get("failure_reason", ""))))
        rounded(d, (x, y, x + 760, y + 138), fill=CARD, outline="#D6DEE9", radius=22)
        draw_fit_text(d, (x + 26, y + 18, x + 725, y + 48), title, 24, INK, False)
        draw_fit_text(d, (x + 26, y + 55, x + 725, y + 82), signal, 18, MUTED, False)
        draw_fit_text(d, (x + 26, y + 90, x + 725, y + 124), "结论：" + reason, 18, RED, False, min_size=15)
    path = OUT / "paper_04_ablation_gate.png"
    img.save(path, quality=95)
    return path


def figure_decodeaware_roadmap() -> Path:
    img, d = canvas("自研 Decode-Aware DFL 协同优化路线", "目标：让训练、导出、NCNN 与飞腾端底层解码拥有同一套几何语义")
    stages = [
        ("结构设计", "per-level RegMax\n按尺度设计中心分布\n减少无效 DFL 输出", BLUE),
        ("训练恢复", "Decode-Aware KD / QAT\nbbox IoU 蒸馏\nDFL KL 与分类蒸馏", VIOLET),
        ("导出一致", "CenterAwareExport\n自定义 centers 入图\nout0-tail 一致性验证", TEAL),
        ("底层解码", "native multi-level tail\n候选筛选与 expectation\n减少通用后处理", GREEN),
        ("数学热区", "AOR / AdvSIMD fast-math\nbatch exp / softmax\n面向 DFL 分布回归", AMBER),
        ("主线候选", "COCO full + 飞腾 E2E\n达标后替换或并入默认路线", RED),
    ]
    card_w, card_h = 225, 238
    for i, (title, body, color) in enumerate(stages):
        x, y = 95 + i * 280, 245
        rounded(d, (x, y, x + card_w, y + card_h), fill=CARD, outline="#D2DBE8", radius=22)
        d.rectangle((x, y, x + card_w, y + 10), fill=color)
        draw_fit_text(d, (x + 26, y + 34, x + card_w - 20, y + 76), title, 28, color, True, min_size=20)
        draw_fit_text(d, (x + 26, y + 93, x + card_w - 20, y + card_h - 22), body, 19, INK, False, min_size=14)
        if i < len(stages) - 1:
            arrow(d, (x + card_w + 8, y + card_h // 2), (x + 272, y + card_h // 2), color="#AAB6C5")
    evidence = [
        ("阶段性精度", "R7D2-672 full COCO\nmAP50-95 达到 0.3720", BLUE),
        ("部署一致", "out0 vs multi-tail\n匹配率 1.0000\nMean IoU 约 0.99", TEAL),
        ("飞腾收益", "multi-tail video E2E\n约 1.07x 可测收益", GREEN),
        ("数学热区", "DFL expectation\nmicrobench 约 2.02x", AMBER),
    ]
    for i, (title, body, color) in enumerate(evidence):
        x, y = 160 + i * 390, 665
        rounded(d, (x, y, x + 320, y + 165), fill=CARD, outline="#D3DCE8", radius=24)
        draw_fit_text(d, (x + 28, y + 24, x + 292, y + 62), title, 27, color, True, min_size=20)
        draw_fit_text(d, (x + 28, y + 76, x + 292, y + 142), body, 24, INK, False, min_size=17)
    draw_fit_text(
        d,
        (120, 940, 1680, 1005),
        "定位：当前不替代默认路线，但已具备升级为下一代主线的技术基础，是下一阶段确定推进的核心创新分支。",
        29,
        INK,
        True,
        min_size=22,
        align="center",
    )
    path = OUT / "paper_05_decodeaware_roadmap.png"
    img.save(path, quality=95)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [
        figure_closed_loop(),
        figure_route_tradeoff(),
        figure_innovation_matrix(),
        figure_ablation_gate(),
        figure_decodeaware_roadmap(),
    ]
    manifest = {"figures": [str(p.relative_to(ROOT)).replace("\\", "/") for p in paths]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in paths:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()

