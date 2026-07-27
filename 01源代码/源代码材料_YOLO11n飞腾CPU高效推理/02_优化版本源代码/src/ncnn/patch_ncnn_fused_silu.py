from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SILU_FLOAT32 = """    else if (activation_type == 7)
    {
        _v = vmulq_f32(_v, sigmoid_ps(_v));
    }
"""

SILU_F16_SCALAR = """    else if (activation_type == 7)
    {
        v = v * (__fp16)(1.f / (1.f + expf(-(float)v)));
    }
"""

SILU_F16X4 = """    else if (activation_type == 7)
    {
        _v = vmul_f16(_v, sigmoid_ps_f16(_v));
    }
"""

SILU_F16X8 = """    else if (activation_type == 7)
    {
        _v = vmulq_f16(_v, sigmoid_ps_f16(_v));
    }
"""

SILU_SCALAR_CASE = """    case 7:
    {
        float x = v;
        float s = std::min(x, 88.3762626647949f);
        s = std::max(s, -88.3762626647949f);
        v = x / (1.f + expf(-s));
        break;
    }
"""

SILU_LAYER_FACTORY = """    else if (activation_type == 7)
    {
        activation = ncnn::create_layer_cpu(ncnn::LayerType::Swish);

        ncnn::ParamDict pd;
        activation->load_param(pd);
    }
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch NCNN fused activation path with exact SiLU activation_type=7")
    parser.add_argument("--ncnn-root", default="/home/thtf/opt/ncnn_20240410")
    return parser.parse_args()


def backup_once(path: Path) -> None:
    backup = path.with_suffix(path.suffix + ".bak_phytium_silu")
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
    if "activation_type == 7" in body:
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

    if "case 7:" not in text:
        case6 = """    case 6:
    {
        float alpha = activation_params[0];
        float beta = activation_params[1];
        float lower = -beta / alpha;
        float upper = (1.f / alpha) + lower;
        if (v < lower)
            v = 0.f;
        else if (v > upper)
            ;
        else
            v = v * (v * alpha + beta);
        break;
    }
"""
        text = text.replace(case6, case6 + SILU_SCALAR_CASE)

    if "activation_type == 7" not in text:
        text = text.replace("\n    if (activation)\n", SILU_LAYER_FACTORY + "\n    if (activation)\n")

    if text != original:
        path.write_text(text, encoding="utf-8")
        return True
    return False


def patch_arm_activation(path: Path) -> bool:
    backup_once(path)
    text = path.read_text(encoding="utf-8")
    original = text
    text = insert_before_function_return(text, "static inline float32x4_t activation_ps(", SILU_FLOAT32)
    text = insert_before_function_return(text, "static inline __fp16 activation_ss_f16(", SILU_F16_SCALAR)
    text = insert_before_function_return(text, "static inline float16x4_t activation_ps_f16(float16x4_t", SILU_F16X4)
    text = insert_before_function_return(text, "static inline float16x8_t activation_ps_f16(float16x8_t", SILU_F16X8)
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
    print("activation_type=7 is exact SiLU/Swish")


if __name__ == "__main__":
    main()

