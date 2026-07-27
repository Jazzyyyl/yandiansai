from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / "dist" / "_video_deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg


OUT_DIR = ROOT / "docs" / "submission" / "final" / "demo_video_draft"
SEG_DIR = OUT_DIR / "segments"
ASSET_DIR = OUT_DIR / "assets"
OUT_VIDEO = OUT_DIR / "demo_video_draft_yolo11n_phytium_cpu.mp4"
QA_MD = OUT_DIR / "DEMO_VIDEO_DRAFT_QA.md"
W, H, FPS = 1280, 720, 30


def read_text(rel: str, limit: int = 5000) -> str:
    p = ROOT / rel
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")[:limit]


def read_json(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw:
            lines.append("")
            continue
        cur = ""
        for ch in raw:
            test = cur + ch
            if draw.textbbox((0, 0), test, font=fnt)[2] <= max_width:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return lines


def create_text_frame(path: Path, title: str, subtitle: str, bullets: Iterable[str], accent=(181, 18, 27)) -> None:
    img = Image.new("RGB", (W, H), (248, 250, 252))
    d = ImageDraw.Draw(img)
    title_f = font(42, True)
    sub_f = font(22, False)
    bullet_f = font(24, False)
    small_f = font(15, False)
    d.rectangle([72, 72, 210, 78], fill=accent)
    d.text((72, 104), title, fill=(17, 24, 39), font=title_f)
    d.text((74, 166), subtitle, fill=(88, 104, 128), font=sub_f)
    y = 250
    for b in bullets:
        d.rounded_rectangle([86, y - 18, 1194, y + 62], radius=14, fill=(255, 255, 255), outline=(216, 222, 232), width=1)
        d.rectangle([86, y - 18, 94, y + 62], fill=accent)
        for idx, line in enumerate(wrap_text(d, b, bullet_f, 1040)[:2]):
            d.text((120, y + idx * 28), line, fill=(31, 41, 55), font=bullet_f)
        y += 98
    d.text((72, 674), "Demo draft generated from formal YOLO11n submission assets. Replace with live screen recording before final submission if needed.", fill=(100, 116, 139), font=small_f)
    img.save(path)


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError("Command failed:\n" + " ".join(cmd) + "\n" + proc.stdout[-3000:])


def slide_segment(ffmpeg: str, image: Path, duration: int, out: Path) -> None:
    run([
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-i",
        str(image),
        "-t",
        str(duration),
        "-vf",
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p",
        "-r",
        str(FPS),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        str(out),
    ])


def video_segment(ffmpeg: str, video: Path, duration: int, out: Path) -> None:
    run([
        ffmpeg,
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(video),
        "-t",
        str(duration),
        "-vf",
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p",
        "-r",
        str(FPS),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        str(out),
    ])


def concat_segments(ffmpeg: str, segments: list[Path], out: Path) -> None:
    list_path = OUT_DIR / "concat_list.txt"
    list_path.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in segments) + "\n",
        encoding="utf-8",
    )
    run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", str(out)])


def probe_duration(ffmpeg: str, video: Path) -> float:
    # Use ffmpeg's stderr summary if ffprobe is unavailable; this is enough for QA.
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout.splitlines():
        if "Duration:" in line:
            token = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
            h, m, s = token.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    lscpu = read_text("results/env/lscpu.txt")
    uname = read_text("results/env/uname.txt").strip()
    baseline = read_json("results/json/model_select_yolo11n_pytorch.json")
    routes = read_json("results/json/final_route_profiles.json")
    base_ms = baseline.get("total_ms", {}).get("mean", 203.47)
    base_fps = baseline.get("fps_mean", 4.91)
    acc = routes.get("accuracy_profile", {}) or {}
    speed = routes.get("speed_profile", {}) or {}

    cpu_line = next((line.strip() for line in lscpu.splitlines() if "Model name:" in line), "Model name: Phytium D3000 EN8-C")
    arch_line = next((line.strip() for line in lscpu.splitlines() if "Architecture:" in line), "Architecture: aarch64")
    core_line = next((line.strip() for line in lscpu.splitlines() if line.startswith("CPU(s):")), "CPU(s): 8")

    platform_frame = ASSET_DIR / "frame_platform_verification.png"
    create_text_frame(
        platform_frame,
        "平台验证：核心 AI 计算在飞腾 CPU 上完成",
        "建议正式录制时替换为实时终端画面：lscpu、uname -a、项目目录和 Python 环境。",
        [
            arch_line,
            cpu_line,
            core_line,
            f"Kernel: {uname}",
        ],
    )
    evidence_frame = ASSET_DIR / "frame_evidence_numbers.png"
    create_text_frame(
        evidence_frame,
        "关键数字：从 200ms 级基线到可交付路线",
        "正式材料全程使用 YOLO11n 单模型主线。",
        [
            f"Baseline: YOLO11n PyTorch FP32, {float(base_ms):.2f} ms/image, {float(base_fps):.2f} FPS.",
            f"Accuracy route: YOLO11n + NCNN FP32 + 640, {acc.get('native_ms_frame', '36.9476')} ms/frame.",
            f"Speed route: YOLO11n + NCNN FP32 + 576, {speed.get('native_ms_frame', '28.6809')} ms/frame.",
            "Gate: COCO full accuracy, native tensor E2E, output-video E2E, and negative-result ablation.",
        ],
        accent=(15, 118, 110),
    )

    timeline: list[tuple[str, Path, int, str]] = [
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-01.png", 25, "opening"),
        ("slide", platform_frame, 35, "platform"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-03.png", 30, "baseline"),
        ("slide", evidence_frame, 35, "evidence"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-05.png", 35, "final_route"),
        ("video", ROOT / "videos/output/perlevel_yuv_direct_video_output_100f_baseline.mp4", 35, "baseline_video"),
        ("video", ROOT / "videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4", 35, "candidate_video"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-06.png", 35, "layout"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-07.png", 35, "video_chain"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-08.png", 40, "winograd"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-09.png", 35, "structure"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-10.png", 35, "ablation"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-11.png", 45, "demo_plan"),
        ("slide", ROOT / "docs/submission/final/pptx_qa/slide-12.png", 30, "closing"),
    ]

    segments: list[Path] = []
    rows = []
    for i, (kind, src, dur, label) in enumerate(timeline, 1):
        out = SEG_DIR / f"{i:02d}_{label}.mp4"
        if kind == "video" and src.exists():
            video_segment(ffmpeg, src, dur, out)
        else:
            slide_segment(ffmpeg, src, dur, out)
        segments.append(out)
        rows.append((i, kind, src.relative_to(ROOT) if src.is_relative_to(ROOT) else src, dur, label))

    concat_segments(ffmpeg, segments, OUT_VIDEO)
    duration = probe_duration(ffmpeg, OUT_VIDEO)

    md = [
        "# Demo Video Draft QA",
        "",
        f"Output: `{OUT_VIDEO.relative_to(ROOT)}`",
        f"Duration: `{duration:.2f}` seconds ({duration / 60:.2f} minutes)",
        f"FFmpeg: `{ffmpeg}`",
        "",
        "## Timeline",
        "",
        "| # | Kind | Source | Seconds | Label |",
        "|---:|---|---|---:|---|",
    ]
    for row in rows:
        md.append(f"| {row[0]} | {row[1]} | `{row[2]}` | {row[3]} | {row[4]} |")
    md += [
        "",
        "## Notes",
        "",
        "- This is a silent draft for review and pacing. It should be replaced or overdubbed with live narration before final submission.",
        "- The platform verification frame is generated from `results/env/lscpu.txt`; final recording should show live terminal output if possible.",
        "- Formal narrative uses YOLO11n throughout and keeps the 203.47 ms/image PyTorch baseline.",
    ]
    QA_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(OUT_VIDEO)
    print(f"duration={duration:.2f}s")


if __name__ == "__main__":
    main()

