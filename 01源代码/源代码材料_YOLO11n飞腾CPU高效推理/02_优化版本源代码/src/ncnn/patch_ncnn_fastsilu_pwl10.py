from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PWL10_SCALAR_HELPER = """
static NCNN_FORCEINLINE float fastsilu_pwl10_activation(float v)
{
    if (v <= -6.f)
        return 0.f;
    if (v >= 6.f)
        return v;

    static const float breaks[11] = {-6.f, -4.f, -3.f, -2.f, -1.f, 0.f, 1.f, 2.f, 3.f, 4.f, 6.f};
    static const float slopes[10] = {
        0.0077567934f, 0.0294396632f, 0.0717770488f, 0.1497384993f, 0.2310585786f,
        0.2310585786f, 0.1497384993f, 0.0717770488f, 0.0294396632f, 0.0077567934f
    };
    static const float intercepts[10] = {
        0.0490133836f, 0.1357448628f, 0.2627570197f, 0.4186799207f, 0.5000000000f,
        0.5000000000f, 0.5813200793f, 0.7372429803f, 0.8642551372f, 0.9509866164f
    };
    for (int i = 0; i < 10; i++)
    {
        if (v < breaks[i + 1])
            return v * (slopes[i] * v + intercepts[i]);
    }
    return v;
}
"""


PWL10_SCALAR_CASE = """    case 9:
    {
        v = fastsilu_pwl10_activation(v);
        break;
    }
"""


PWL10_LAYER_FACTORY = """    else if (activation_type == 9)
    {
        activation = ncnn::create_layer_cpu(ncnn::LayerType::Swish);

        ncnn::ParamDict pd;
        activation->load_param(pd);
    }
"""


PWL10_FLOAT32 = """    else if (activation_type == 9)
    {
        float32x4_t sig = vbslq_f32(vcgeq_f32(_v, vdupq_n_f32(6.f)), vdupq_n_f32(1.f), vdupq_n_f32(0.f));

        uint32x4_t mask0 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(-6.f)), vcltq_f32(_v, vdupq_n_f32(-4.f)));
        sig = vbslq_f32(mask0, vmlaq_n_f32(vdupq_n_f32(0.0490133836f), _v, 0.0077567934f), sig);
        uint32x4_t mask1 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(-4.f)), vcltq_f32(_v, vdupq_n_f32(-3.f)));
        sig = vbslq_f32(mask1, vmlaq_n_f32(vdupq_n_f32(0.1357448628f), _v, 0.0294396632f), sig);
        uint32x4_t mask2 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(-3.f)), vcltq_f32(_v, vdupq_n_f32(-2.f)));
        sig = vbslq_f32(mask2, vmlaq_n_f32(vdupq_n_f32(0.2627570197f), _v, 0.0717770488f), sig);
        uint32x4_t mask3 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(-2.f)), vcltq_f32(_v, vdupq_n_f32(-1.f)));
        sig = vbslq_f32(mask3, vmlaq_n_f32(vdupq_n_f32(0.4186799207f), _v, 0.1497384993f), sig);
        uint32x4_t mask4 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(-1.f)), vcltq_f32(_v, vdupq_n_f32(0.f)));
        sig = vbslq_f32(mask4, vmlaq_n_f32(vdupq_n_f32(0.5000000000f), _v, 0.2310585786f), sig);
        uint32x4_t mask5 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(0.f)), vcltq_f32(_v, vdupq_n_f32(1.f)));
        sig = vbslq_f32(mask5, vmlaq_n_f32(vdupq_n_f32(0.5000000000f), _v, 0.2310585786f), sig);
        uint32x4_t mask6 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(1.f)), vcltq_f32(_v, vdupq_n_f32(2.f)));
        sig = vbslq_f32(mask6, vmlaq_n_f32(vdupq_n_f32(0.5813200793f), _v, 0.1497384993f), sig);
        uint32x4_t mask7 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(2.f)), vcltq_f32(_v, vdupq_n_f32(3.f)));
        sig = vbslq_f32(mask7, vmlaq_n_f32(vdupq_n_f32(0.7372429803f), _v, 0.0717770488f), sig);
        uint32x4_t mask8 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(3.f)), vcltq_f32(_v, vdupq_n_f32(4.f)));
        sig = vbslq_f32(mask8, vmlaq_n_f32(vdupq_n_f32(0.8642551372f), _v, 0.0294396632f), sig);
        uint32x4_t mask9 = vandq_u32(vcgeq_f32(_v, vdupq_n_f32(4.f)), vcltq_f32(_v, vdupq_n_f32(6.f)));
        sig = vbslq_f32(mask9, vmlaq_n_f32(vdupq_n_f32(0.9509866164f), _v, 0.0077567934f), sig);
        _v = vmulq_f32(_v, sig);
    }
"""


PWL10_F16_SCALAR = """    else if (activation_type == 9)
    {
        v = (__fp16)fastsilu_pwl10_activation((float)v);
    }
"""


PWL10_F16X4 = """    else if (activation_type == 9)
    {
        _v = vmul_f16(_v, sigmoid_ps_f16(_v));
    }
"""


PWL10_F16X8 = """    else if (activation_type == 9)
    {
        _v = vmulq_f16(_v, sigmoid_ps_f16(_v));
    }
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch NCNN fused activation path with FastSiLU PWL10 activation_type=9")
    parser.add_argument("--ncnn-root", default="/home/thtf/opt/ncnn_20240410")
    return parser.parse_args()


def backup_once(path: Path) -> None:
    backup = path.with_suffix(path.suffix + ".bak_phytium_pwl10")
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
    if "activation_type == 9" in body:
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
    if "fastsilu_pwl10_activation" not in text:
        text = text.replace('#include "layer_type.h"\n', '#include "layer_type.h"\n' + PWL10_SCALAR_HELPER + "\n")
    if "case 9:" not in text:
        marker = """    case 8:
    {
        v = fastsilu_lut512_activation(v);
        break;
    }
"""
        if marker not in text:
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
            raise RuntimeError("activation_type=7/8 case not found; run exact SiLU patch first")
        text = text.replace(marker, marker + PWL10_SCALAR_CASE)
    if "activation_type == 9" not in text:
        marker = """    else if (activation_type == 8)
    {
        activation = ncnn::create_layer_cpu(ncnn::LayerType::Swish);

        ncnn::ParamDict pd;
        activation->load_param(pd);
    }
"""
        if marker not in text:
            marker = """    else if (activation_type == 7)
    {
        activation = ncnn::create_layer_cpu(ncnn::LayerType::Swish);

        ncnn::ParamDict pd;
        activation->load_param(pd);
    }
"""
        if marker not in text:
            raise RuntimeError("activation_type=7/8 factory branch not found; run exact SiLU patch first")
        text = text.replace(marker, marker + PWL10_LAYER_FACTORY)
    if text != original:
        path.write_text(text, encoding="utf-8")
        return True
    return False


def patch_arm_activation(path: Path) -> bool:
    backup_once(path)
    text = path.read_text(encoding="utf-8")
    original = text
    text = insert_before_function_return(text, "static inline float32x4_t activation_ps(", PWL10_FLOAT32)
    text = insert_before_function_return(text, "static inline __fp16 activation_ss_f16(", PWL10_F16_SCALAR)
    text = insert_before_function_return(text, "static inline float16x4_t activation_ps_f16(float16x4_t", PWL10_F16X4)
    text = insert_before_function_return(text, "static inline float16x8_t activation_ps_f16(float16x8_t", PWL10_F16X8)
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
    print("activation_type=9 is FastSiLU PWL10 over [-6, 6]")


if __name__ == "__main__":
    main()

