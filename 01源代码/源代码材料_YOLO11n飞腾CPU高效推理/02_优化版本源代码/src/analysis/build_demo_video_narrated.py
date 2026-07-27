from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / "dist" / "_video_deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import imageio_ffmpeg


OUT_DIR = ROOT / "docs" / "submission" / "final" / "demo_video_draft"
DRAFT_VIDEO = OUT_DIR / "demo_video_draft_yolo11n_phytium_cpu.mp4"
FINAL_VIDEO = OUT_DIR / "demo_video_narrated_yolo11n_phytium_cpu.mp4"
NARRATION_SCRIPT = OUT_DIR / "narration_script.md"
ASS_PATH = OUT_DIR / "narration_subtitles.ass"
TTS_DIR = OUT_DIR / "tts"
QA_MD = OUT_DIR / "NARRATED_VIDEO_QA.md"
FPS = 30


SEGMENTS = [
    (0, 25, "开场：我们选择 YOLO11n 作为全程主线，在飞腾 CPU 上完成从能跑到高效的系统优化。初始 PyTorch 基线约二百零三毫秒每张图，优化后形成 NCNN 高精度路线和五七六速度路线。"),
    (25, 60, "平台验证：核心 AI 计算在飞腾 CPU 上完成。正式录制时建议切到终端，展示 lscpu、uname、Python 环境和项目目录，证明不是 GPU 或 NPU 路线。"),
    (60, 90, "基线说明：我们的 baseline 固定为 YOLO11n PyTorch FP32，单图总耗时二百零三点四七毫秒，吞吐约四点九一 FPS。这是后续所有优化的起点。"),
    (90, 125, "关键结果：高精度默认路线是 YOLO11n 加 NCNN FP32 加六四零输入，native E2E 约三十六点九五毫秒每帧。速度优先路线采用五七六尺寸导出，约二十八点六八毫秒每帧。"),
    (125, 160, "Speed Accuracy 权衡：六四零路线精度更稳，五七六路线用可接受的精度损失换取更高吞吐。正式交付默认选择六四零，演示吞吐优先时展示五七六。"),
    (160, 195, "这里展示 baseline 视频段。它用于说明同一视频、同一平台、同一口径下，未充分优化的视频推理链路仍有明显吞吐瓶颈。"),
    (195, 230, "这里展示优化后候选视频段。正式输出视频路径包含预处理、推理、后处理、画框和编码，因此比只测单算子更接近真实交付场景。"),
    (230, 265, "主创新一是飞腾感知的 NCNN packing 和 layout 策略。我们用真实 video tensor 和 COCO tensor 测量，选择最适合 YOLO11n 主耗时段的运行时配置。"),
    (265, 300, "主创新二是视频链路优化。我们把 FFmpeg 读帧、YUV420p direct 预处理、per level tail 解码和正式输出视频路径组合起来，而不是简单套图片循环。"),
    (300, 340, "源码级候选创新是 NCNN Winograd N88 热分支。当前收益不大，但输出 exact，证明我们已经进入 kernel、tile、pack8 和 cache 路径，而不只是调外层参数。"),
    (340, 375, "模型结构潜力方向是 per level DFL 和 Decode Aware 系列。目标是让训练中心、导出图和底层 tail decode 一致，这是最可能发展成自研结构创新的方向。"),
    (375, 410, "负结果同样重要。INT8、激活近似和无训练结构裁剪没有被包装成成果，而是按统一 gate 判断：速度、精度和稳定性必须同时达标。"),
    (410, 455, "演示安排建议是先验证平台，再展示基线和优化结果，然后讲 layout、Winograd、YUV 视频链路和结构探索，最后展示负结果与可复现脚本。"),
    (455, 485, "总结：我们完成的不只是一次推理框架迁移，而是在飞腾 CPU 上建立了可解释、可复现、可继续深化的 YOLO11n 高效推理优化体系。"),
]


def ass_time(seconds: float) -> str:
    cs = int(round(seconds * 100))
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    c = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def wrap_ass(text: str, limit: int = 28) -> str:
    lines = []
    cur = ""
    for ch in text:
        if len(cur) >= limit and ch in "，。；、 ":
            lines.append(cur.strip("，。；、 "))
            cur = ""
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return r"\N".join(lines[:3])


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError("Command failed:\n" + " ".join(cmd) + "\n" + proc.stdout[-4000:])


def probe_duration(ffmpeg: str, video: Path) -> float:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout.splitlines():
        if "Duration:" in line:
            token = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
            h, m, s = token.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


def write_subtitles() -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Microsoft YaHei,30,&H00FFFFFF,&H000000FF,&H7A111827,&HAA111827,-1,0,0,0,100,100,0,0,1,2,0,2,70,70,48,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for start, end, text in SEGMENTS:
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{wrap_ass(text)}")
    ASS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    srt_lines = []
    for idx, (start, end, text) in enumerate(SEGMENTS, 1):
        srt_lines += [str(idx), f"{srt_time(start)} --> {srt_time(end)}", text, ""]
    (OUT_DIR / "narration_subtitles.srt").write_text("\n".join(srt_lines), encoding="utf-8")


def write_script() -> None:
    lines = [
        "# 演示视频旁白稿",
        "",
        "说明：本稿与 `demo_video_narrated_yolo11n_phytium_cpu.mp4` 的字幕和 TTS 旁白对应。正式提交前可以用真人讲解替换该 TTS 音轨。",
        "",
        "| Start | End | Narration |",
        "|---:|---:|---|",
    ]
    for start, end, text in SEGMENTS:
        lines.append(f"| {start}s | {end}s | {text} |")
    NARRATION_SCRIPT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tts_assets(ffmpeg: str) -> Path:
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = TTS_DIR / "tts_segments.json"
    ps1_path = TTS_DIR / "make_tts.ps1"
    raw_dir = TTS_DIR / "raw"
    fixed_dir = TTS_DIR / "fixed"
    raw_dir.mkdir(exist_ok=True)
    fixed_dir.mkdir(exist_ok=True)

    payload = [
        {"index": i + 1, "text": text, "raw": str((raw_dir / f"seg_{i+1:02d}.wav").resolve())}
        for i, (_, _, text) in enumerate(SEGMENTS)
    ]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ps1_path.write_text(
        r"""
param([string]$JsonPath)
Add-Type -AssemblyName System.Speech
$segments = Get-Content -Raw -Encoding UTF8 $JsonPath | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try { $synth.SelectVoice("Microsoft Huihui Desktop") } catch {}
$synth.Rate = 0
$synth.Volume = 100
foreach ($seg in $segments) {
  $out = [string]$seg.raw
  $dir = Split-Path -Parent $out
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  $synth.SetOutputToWaveFile($out)
  $synth.Speak([string]$seg.text)
  $synth.SetOutputToNull()
}
""".strip()
        + "\n",
        encoding="utf-8-sig",
    )
    run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1_path), "-JsonPath", str(json_path)])

    fixed_paths = []
    concat_list = TTS_DIR / "audio_concat.txt"
    for i, (start, end, _text) in enumerate(SEGMENTS, 1):
        raw = raw_dir / f"seg_{i:02d}.wav"
        fixed = fixed_dir / f"seg_{i:02d}_fixed.wav"
        duration = end - start
        run([ffmpeg, "-y", "-i", str(raw), "-af", f"apad,atrim=0:{duration}", "-ar", "44100", "-ac", "2", str(fixed)])
        fixed_paths.append(fixed)
    concat_list.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in fixed_paths) + "\n", encoding="utf-8")
    audio_out = TTS_DIR / "narration_audio.wav"
    run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(audio_out)])
    return audio_out


def render_final(ffmpeg: str, audio: Path) -> None:
    filter_path = ASS_PATH.name
    # Use relative paths under OUT_DIR to avoid Windows drive-letter escaping in ffmpeg filters.
    run(
        [
            ffmpeg,
            "-y",
            "-i",
            DRAFT_VIDEO.name,
            "-i",
            str(audio.relative_to(OUT_DIR)).replace("\\", "/"),
            "-vf",
            f"ass={filter_path}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            FINAL_VIDEO.name,
        ],
        cwd=OUT_DIR,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if not DRAFT_VIDEO.exists():
        raise FileNotFoundError(DRAFT_VIDEO)
    write_script()
    write_subtitles()
    audio = write_tts_assets(ffmpeg)
    render_final(ffmpeg, audio)
    duration = probe_duration(ffmpeg, FINAL_VIDEO)
    QA_MD.write_text(
        "\n".join(
            [
                "# Narrated Demo Video QA",
                "",
                f"Output: `{FINAL_VIDEO.relative_to(ROOT)}`",
                f"Duration: `{duration:.2f}` seconds ({duration / 60:.2f} minutes)",
                "Audio: Windows System.Speech TTS, voice `Microsoft Huihui Desktop` if available.",
                "Subtitles: burned-in ASS subtitles generated from `narration_script.md`.",
                "",
                "## Notes",
                "",
                "- This is a near-final narrated draft. Human narration and live terminal recording are still preferred for the final contest submission.",
                "- Formal narrative uses YOLO11n throughout and keeps the YOLO11n PyTorch FP32 baseline at about 203.47 ms/image.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(FINAL_VIDEO)
    print(f"duration={duration:.2f}s")


if __name__ == "__main__":
    main()

