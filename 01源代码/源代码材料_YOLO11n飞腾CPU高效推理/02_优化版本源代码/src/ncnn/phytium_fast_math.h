#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PHYTIUM_FASTMATH_HAS_NEON 1
#else
#define PHYTIUM_FASTMATH_HAS_NEON 0
#endif

#if defined(PHYTIUM_HAVE_AOR_MATHLIB) && PHYTIUM_FASTMATH_HAS_NEON
extern "C" {
__attribute__((aarch64_vector_pcs)) float32x4_t _ZGVnN4v_expf(float32x4_t);
__attribute__((aarch64_vector_pcs)) float32x4_t _ZGVnN4v_expf_1u(float32x4_t);
}
#define PHYTIUM_FASTMATH_HAS_AORLIB 1
#else
#define PHYTIUM_FASTMATH_HAS_AORLIB 0
#endif

namespace phytium {
namespace fastmath {

inline float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

inline float bit_expf_neg_clamped(float x) {
    x = clampf(x, -10.0f, 0.0f);
    const int32_t bits = static_cast<int32_t>(12102203.0f * x + 1065353216.0f);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float sigmoid_rank(float x) {
    const float ax = std::fabs(x);
    return 0.5f * (x / (1.0f + ax) + 1.0f);
}

inline float sigmoid_poly5(float x) {
    x = clampf(x, -4.0f, 4.0f);
    const float x2 = x * x;
    const float y = 0.5f + x * (0.25f + x2 * (-1.0f / 48.0f + x2 * (1.0f / 480.0f)));
    return clampf(y, 0.0f, 1.0f);
}

#if PHYTIUM_FASTMATH_HAS_NEON
inline float32x4_t bit_expf4_neg_clamped(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(-10.0f));
    const float32x4_t bits_f = vmlaq_n_f32(vdupq_n_f32(1065353216.0f), x, 12102203.0f);
    const int32x4_t bits_i = vcvtq_s32_f32(bits_f);
    return vreinterpretq_f32_s32(bits_i);
}

inline float32x4_t aor_expf4_neg_clamped(float32x4_t x) {
    // AOR-derived AdvSIMD expf core specialized for DFL softmax where x <= 0.
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(-10.0f));
    const float ln2_c02_data[4] = {
        0x1.62e4p-1f,
        0x1.7f7d1cp-20f,
        0x1.0e4020p-7f,
        0x1.555e66p-3f,
    };
    const float32x4_t ln2_c02 = vld1q_f32(ln2_c02_data);
    const float32x4_t inv_ln2 = vdupq_n_f32(0x1.715476p+0f);
    const float32x4_t c1 = vdupq_n_f32(0x1.573e2ep-5f);
    const float32x4_t c3 = vdupq_n_f32(0x1.fffdb6p-2f);
    const float32x4_t c4 = vdupq_n_f32(0x1.ffffecp-1f);
    const uint32x4_t exponent_bias = vdupq_n_u32(0x3f800000u);

    const float32x4_t n = vrndaq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_laneq_f32(x, n, ln2_c02, 0);
    r = vfmsq_laneq_f32(r, n, ln2_c02, 1);
    const uint32x4_t e = vshlq_n_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(n)), 23);
    const float32x4_t scale = vreinterpretq_f32_u32(vaddq_u32(e, exponent_bias));

    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_laneq_f32(c1, r, ln2_c02, 2);
    float32x4_t q = vfmaq_laneq_f32(c3, r, ln2_c02, 3);
    q = vfmaq_f32(q, p, r2);
    p = vmulq_f32(c4, r);
    const float32x4_t poly = vfmaq_f32(p, q, r2);
    return vfmaq_f32(scale, poly, scale);
}

inline float32x4_t aorlib_expf4(float32x4_t x) {
#if PHYTIUM_FASTMATH_HAS_AORLIB
    return _ZGVnN4v_expf(x);
#else
    return aor_expf4_neg_clamped(x);
#endif
}

inline float32x4_t sigmoid_rank4(float32x4_t x) {
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), ax);
    float32x4_t recip = vrecpeq_f32(denom);
    recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
    recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
    const float32x4_t y = vmulq_f32(x, recip);
    return vmlaq_n_f32(vdupq_n_f32(0.5f), y, 0.5f);
}

inline float32x4_t sigmoid_poly5_4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(4.0f)), vdupq_n_f32(-4.0f));
    const float32x4_t x2 = vmulq_f32(x, x);
    // Use the explicit polynomial rather than Horner-with-shared coefficients
    // so the benchmark reflects the simple score-kernel candidate.
    const float32x4_t x3 = vmulq_f32(x2, x);
    const float32x4_t x5 = vmulq_f32(x3, x2);
    float32x4_t y = vmlaq_n_f32(vdupq_n_f32(0.5f), x, 0.25f);
    y = vmlaq_n_f32(y, x3, -1.0f / 48.0f);
    y = vmlaq_n_f32(y, x5, 1.0f / 480.0f);
    return vmaxq_f32(vminq_f32(y, vdupq_n_f32(1.0f)), vdupq_n_f32(0.0f));
}

inline float32x4_t sigmoid_aor4(float32x4_t x) {
    const uint32x4_t pos_mask = vcgeq_f32(x, vdupq_n_f32(0.0f));
    const float32x4_t e_pos = aor_expf4_neg_clamped(vnegq_f32(x));
    const float32x4_t e_neg = aor_expf4_neg_clamped(x);
    const float32x4_t e = vbslq_f32(pos_mask, e_pos, e_neg);
    const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), e);
    float32x4_t recip = vrecpeq_f32(denom);
    recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
    recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
    const float32x4_t neg_out = vmulq_f32(e, recip);
    return vbslq_f32(pos_mask, recip, neg_out);
}
#endif

inline void exp_batch_bit(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, bit_expf4_neg_clamped(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = bit_expf_neg_clamped(src[i]);
    }
}

inline void exp_batch_aor(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, aor_expf4_neg_clamped(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = std::exp(src[i]);
    }
}

inline void exp_batch_aorlib(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, aorlib_expf4(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = std::exp(clampf(src[i], -10.0f, 0.0f));
    }
}

inline void sigmoid_batch_rank(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, sigmoid_rank4(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = sigmoid_rank(src[i]);
    }
}

inline void sigmoid_batch_poly5(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, sigmoid_poly5_4(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = sigmoid_poly5(src[i]);
    }
}

inline void sigmoid_batch_aor(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, sigmoid_aor4(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
    }
}

} // namespace fastmath
} // namespace phytium

