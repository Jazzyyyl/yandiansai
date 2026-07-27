from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path


def make_lut_values(nodes: int = 512, lo: float = -4.0, hi: float = 8.0) -> str:
    vals = []
    for i in range(nodes):
        x = lo + (hi - lo) * i / (nodes - 1)
        y = x / (1.0 + math.exp(-x))
        vals.append(f"{y:.9g}f")
    lines = []
    for i in range(0, len(vals), 8):
        lines.append("    " + ", ".join(vals[i : i + 8]) + ",")
    return "\n".join(lines)


FASTSILU_HELPER = f"""
static NCNN_FORCEINLINE float fastsilu_lut512_activation(float v)
{{
    if (v <= -4.f)
        return 0.f;
    if (v >= 8.f)
        return v;

    static const float lut[512] = {{
{make_lut_values()}
    }};

    const float t = (v + 4.f) * (511.f / 12.f);
    int idx = (int)t;
    if (idx < 0)
        idx = 0;
    if (idx > 510)
        idx = 510;
    const float frac = t - idx;
    return lut[idx] * (1.f - frac) + lut[idx + 1] * frac;
}}
"""


FASTSILU_SCALAR_CASE = """    case 8:
    {
        v = fastsilu_lut512_activation(v);
        break;
    }
"""


FASTSILU_LAYER_FACTORY = """    else if (activation_type == 8)
    {
        activation = ncnn::create_layer_cpu(ncnn::LayerType::Swish);

        ncnn::ParamDict pd;
        activation->load_param(pd);
    }
"""


FASTSILU_FLOAT32 = """    else if (activation_type == 8)
    {
        float v0 = fastsilu_lut512_activation(vgetq_lane_f32(_v, 0));
        float v1 = fastsilu_lut512_activation(vgetq_lane_f32(_v, 1));
        float v2 = fastsilu_lut512_activation(vgetq_lane_f32(_v, 2));
        float v3 = fastsilu_lut512_activation(vgetq_lane_f32(_v, 3));
        _v = vsetq_lane_f32(v0, _v, 0);
        _v = vsetq_lane_f32(v1, _v, 1);
        _v = vsetq_lane_f32(v2, _v, 2);
        _v = vsetq_lane_f32(v3, _v, 3);
    }
"""


FASTSILU_F16_SCALAR = """    else if (activation_type == 8)
    {
        v = (__fp16)fastsilu_lut512_activation((float)v);
    }
"""


FASTSILU_F16X4 = """    else if (activation_type == 8)
    {
        _v = vmul_f16(_v, sigmoid_ps_f16(_v));
    }
"""


FASTSILU_F16X8 = """    else if (activation_type == 8)
    {
        _v = vmulq_f16(_v, sigmoid_ps_f16(_v));
    }
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch NCNN fused activation path with FastSiLU LUT activation_type=8")
    parser.add_argument("--ncnn-root", default="/home/thtf/opt/ncnn_20240410")
    return parser.parse_args()


def backup_once(path: Path) -> None:
    backup = path.with_suffix(path.suffix + ".bak_phytium_fastsilu")
    if not backup.exists():
        shutil.copy2(path, backup)


def find_function(text: str, signature: str) -> tuple[int, int]:
    start = text.find(signature)
    if start < 0:
        raise RuntimeError(f"function signature not found: {signature}")
    brace = text.find("{", start)
    if brace < 0:
        raise RuntimeError(f"function brace not found: {signature}")
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
    raise RuntimeError(f"function end not found: {signature}")


def insert_before_function_return(text: str, signature: str, snippet: str) -> str:
    start, end = find_function(text, signature)
    body = text[start:end]
    if "activation_type == 8" in body:
        return text
    marker = "\n    return "
    pos = body.rfind(marker)
    if pos < 0:
        raise RuntimeError(f"return marker not found in {signature}")
    body = body[:pos] + snippet + body[pos:]
    return text[:start] + body + text[end:]


def patch_fused_activation(path: Path) -> bool:
    backup_once(path)
    text = path.read_text(encoding="utf-8")
    original = text
    if "fastsilu_lut512_activation" not in text:
        text = text.replace('#include "layer_type.h"\n', '#include "layer_type.h"\n' + FASTSILU_HELPER + "\n")
    if "case 8:" not in text:
        marker = """    case 7:
    {
        float x = v;
        float s = std::min(x, 88.3762626647949f);
        s = std::max(s, -88.3762626647949f);
        v = x / (1.f + expf(-s));
        break;
    }
"""
        if marker not in text:
            raise RuntimeError("activation_type=7 case not found; run exact SiLU patch first")
        text = text.replace(marker, marker + FASTSILU_SCALAR_CASE)
    if "activation_type == 8" not in text:
        marker = """    else if (activation_type == 7)
    {
        activation = ncnn::create_layer_cpu(ncnn::LayerType::Swish);

        ncnn::ParamDict pd;
        activation->load_param(pd);
    }
"""
        if marker not in text:
            raise RuntimeError("activation_type=7 factory branch not found; run exact SiLU patch first")
        text = text.replace(marker, marker + FASTSILU_LAYER_FACTORY)
    if text != original:
        path.write_text(text, encoding="utf-8")
        return True
    return False


def patch_arm_activation(path: Path) -> bool:
    backup_once(path)
    text = path.read_text(encoding="utf-8")
    original = text
    text = insert_before_function_return(text, "static inline float32x4_t activation_ps(", FASTSILU_FLOAT32)
    text = insert_before_function_return(text, "static inline __fp16 activation_ss_f16(", FASTSILU_F16_SCALAR)
    text = insert_before_function_return(text, "static inline float16x4_t activation_ps_f16(float16x4_t", FASTSILU_F16X4)
    text = insert_before_function_return(text, "static inline float16x8_t activation_ps_f16(float16x8_t", FASTSILU_F16X8)
    if text != original:
        path.write_text(text, encoding="utf-8")
        return True
    return False


def main() -> None:
    args = parse_args()
    ncnn_root = Path(args.ncnn_root)
    fused = ncnn_root / "src/layer/fused_activation.h"
    arm = ncnn_root / "src/layer/arm/arm_activation.h"
    changed = {
        str(fused): patch_fused_activation(fused),
        str(arm): patch_arm_activation(arm),
    }
    for path, did_change in changed.items():
        print(f"{path}: {'patched' if did_change else 'already patched'}")
    print("activation_type=8 is FastSiLU LUT-512 over [-4, 8] with asymptotic saturation")


if __name__ == "__main__":
    main()

