#include "mat.h"
#include "option.h"
#include "cpu.h"

#include <arm_neon.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer/arm/arm_usability.h"

namespace ncnn {
#if __ARM_NEON && __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#include "layer/arm/convolution_3x3_winograd_fp16s.h"
#endif
} // namespace ncnn

namespace {

constexpr int kWinogradBatch = 64;

struct Shape {
    const char* name;
    int w;
    int h;
    int in_c;
    int max_jj;
    int max_kk;
};

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double min = 0.0;
    double max = 0.0;
};

struct DiffStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    int mismatches_gt_0 = 0;
};

int int_arg(int argc, char** argv, const char* key, int fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return std::atoi(argv[i + 1]);
        }
    }
    return fallback;
}

std::string string_arg(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

Stats summarize(std::vector<double> values) {
    if (values.empty()) {
        return {};
    }
    std::sort(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    auto pct = [&](double p) {
        const double pos = (values.size() - 1) * p;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, values.size() - 1);
        const double frac = pos - lo;
        return values[lo] * (1.0 - frac) + values[hi] * frac;
    };
    Stats s;
    s.mean = sum / values.size();
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.min = values.front();
    s.max = values.back();
    return s;
}

float pseudo_random(size_t i) {
    uint32_t x = static_cast<uint32_t>(i * 1664525u + 1013904223u);
    x ^= x >> 16;
    return (static_cast<int>(x & 2047u) - 1024) / 2048.0f;
}

void fill_fp16(__fp16* ptr, size_t n, float scale, size_t seed) {
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = static_cast<__fp16>(pseudo_random(i + seed) * scale);
    }
}

size_t packed_elements(const ncnn::Mat& mat) {
    return static_cast<size_t>(mat.w) * mat.h * mat.c * mat.elempack;
}

ncnn::Mat make_bottom_blob(const Shape& s) {
    if (s.in_c % 8 != 0) {
        throw std::runtime_error("input channels must be divisible by 8");
    }
    ncnn::Mat bottom(s.w, s.h, s.in_c / 8, static_cast<size_t>(16u), 8);
    fill_fp16(reinterpret_cast<__fp16*>(static_cast<void*>(bottom)), packed_elements(bottom), 1.0f, 17);
    return bottom;
}

size_t b_layout_index(int max_jj, int kk, int b, int jj) {
    const int kk_group = kk / 8;
    const int lane = kk % 8;
    return (static_cast<size_t>(kk_group) * kWinogradBatch * max_jj * 8)
         + (static_cast<size_t>(b) * max_jj * 8)
         + (static_cast<size_t>(jj) * 8)
         + static_cast<size_t>(lane);
}

std::vector<size_t> make_b_to_bt_map(int max_jj, int max_kk) {
    std::vector<size_t> map(static_cast<size_t>(max_kk) * kWinogradBatch * max_jj);
    auto emit_jj_block = [&](int b, int jj0, int jj_block, size_t& pp) {
        int kk = 0;
        auto emit_kk_block = [&](int kk0, int kk_block) {
            for (int ik = 0; ik < kk_block; ++ik) {
                for (int ij = 0; ij < jj_block; ++ij) {
                    map[b_layout_index(max_jj, kk0 + ik, b, jj0 + ij)] = pp++;
                }
            }
        };
        for (; kk + 7 < max_kk; kk += 8) emit_kk_block(kk, 8);
        for (; kk + 3 < max_kk; kk += 4) emit_kk_block(kk, 4);
        for (; kk + 1 < max_kk; kk += 2) emit_kk_block(kk, 2);
        for (; kk < max_kk; kk++) emit_kk_block(kk, 1);
    };

    const size_t row_stride = static_cast<size_t>(max_jj) * max_kk;
    for (int b = 0; b < kWinogradBatch; ++b) {
        size_t pp = static_cast<size_t>(b) * row_stride;
        int jj = 0;
        for (; jj + 11 < max_jj; jj += 12) emit_jj_block(b, jj, 12, pp);
        for (; jj + 7 < max_jj; jj += 8) emit_jj_block(b, jj, 8, pp);
        for (; jj + 3 < max_jj; jj += 4) emit_jj_block(b, jj, 4, pp);
        for (; jj + 1 < max_jj; jj += 2) emit_jj_block(b, jj, 2, pp);
        for (; jj < max_jj; jj++) emit_jj_block(b, jj, 1, pp);
    }
    return map;
}

void scatter_vec_to_bt(float16x8_t value, __fp16* bt, const std::vector<size_t>& map, int max_jj, int kk, int b, int jj) {
    alignas(16) __fp16 lanes[8];
    vst1q_f16(lanes, value);
    const size_t base = b_layout_index(max_jj, kk, b, jj);
    for (int lane = 0; lane < 8; ++lane) {
        bt[map[base + lane]] = lanes[lane];
    }
}

void transform_input_fused_scatter_pack8(const ncnn::Mat& bottom_blob, ncnn::Mat& BT, int j, int max_jj, int k, int max_kk,
                                         const std::vector<size_t>& b_to_bt, int nT) {
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int elempack = bottom_blob.elempack;
    if (elempack != 8 || max_kk % 8 != 0) {
        throw std::runtime_error("fused prototype supports elempack=8 and max_kk multiple of 8 only");
    }
    const int w_tiles = (w + 3) / 6;
    const int groups = max_kk / 8;
    __fp16* bt = reinterpret_cast<__fp16*>(static_cast<void*>(BT));

    #pragma omp parallel for collapse(2) num_threads(nT) schedule(static)
    for (int ppkk = 0; ppkk < groups; ++ppkk) {
        for (int jj = 0; jj < max_jj; ++jj) {
            const int kk = ppkk * 8;
            const int ti = (j + jj) / w_tiles;
            const int tj = (j + jj) % w_tiles;
            const __fp16* r0 = bottom_blob.channel((k + kk) / elempack).row<const __fp16>(ti * 6) + (tj * 6) * elempack;

            alignas(16) __fp16 tmp[8][8][8];
            const __fp16 coeffs[8] = {5.25f, -4.25f, -1.25f, 0.25f, -2.5f, 0.5f, 2.f, 4.f};
            const float16x8_t _coeffs = vld1q_f16(coeffs);

            for (int m = 0; m < 8; ++m) {
                float16x8_t _r0 = vdupq_n_f16(0.f);
                float16x8_t _r1 = vdupq_n_f16(0.f);
                float16x8_t _r2 = vdupq_n_f16(0.f);
                float16x8_t _r3 = vdupq_n_f16(0.f);
                float16x8_t _r4 = vdupq_n_f16(0.f);
                float16x8_t _r5 = vdupq_n_f16(0.f);
                float16x8_t _r6 = vdupq_n_f16(0.f);
                float16x8_t _r7 = vdupq_n_f16(0.f);

                if (ti * 6 + m < h) {
                    _r0 = vld1q_f16(r0);
                    if (tj * 6 + 1 < w) _r1 = vld1q_f16(r0 + 8);
                    if (tj * 6 + 2 < w) _r2 = vld1q_f16(r0 + 16);
                    if (tj * 6 + 3 < w) _r3 = vld1q_f16(r0 + 24);
                    if (tj * 6 + 4 < w) _r4 = vld1q_f16(r0 + 32);
                    if (tj * 6 + 5 < w) _r5 = vld1q_f16(r0 + 40);
                    if (tj * 6 + 6 < w) _r6 = vld1q_f16(r0 + 48);
                    if (tj * 6 + 7 < w) _r7 = vld1q_f16(r0 + 56);
                }

                const float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6), _r4, _coeffs, 1);
                const float16x8_t _tmp12b = vfmaq_laneq_f16(vaddq_f16(_r1, _r5), _r3, _coeffs, 1);
                const float16x8_t _tmp34a = vfmaq_laneq_f16(vfmaq_laneq_f16(_r6, _r2, _coeffs, 3), _r4, _coeffs, 2);
                const float16x8_t _tmp34b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 5), _r3, _coeffs, 4), _r5, _coeffs, 6);
                const float16x8_t _tmp56a = vfmaq_laneq_f16(_r6, vfmaq_laneq_f16(_r2, _r4, _coeffs, 2), _coeffs, 7);
                const float16x8_t _tmp56b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 6), _r3, _coeffs, 4), _r5, _coeffs, 5);

                const float16x8_t _tmp0 = vfmaq_laneq_f16(vsubq_f16(_r0, _r6), vsubq_f16(_r4, _r2), _coeffs, 0);
                const float16x8_t _tmp1 = vaddq_f16(_tmp12a, _tmp12b);
                const float16x8_t _tmp2 = vsubq_f16(_tmp12a, _tmp12b);
                const float16x8_t _tmp3 = vaddq_f16(_tmp34a, _tmp34b);
                const float16x8_t _tmp4 = vsubq_f16(_tmp34a, _tmp34b);
                const float16x8_t _tmp5 = vaddq_f16(_tmp56a, _tmp56b);
                const float16x8_t _tmp6 = vsubq_f16(_tmp56a, _tmp56b);
                const float16x8_t _tmp7 = vfmaq_laneq_f16(vsubq_f16(_r7, _r1), vsubq_f16(_r3, _r5), _coeffs, 0);

                vst1q_f16(tmp[0][m], _tmp0);
                vst1q_f16(tmp[1][m], _tmp1);
                vst1q_f16(tmp[2][m], _tmp2);
                vst1q_f16(tmp[3][m], _tmp3);
                vst1q_f16(tmp[4][m], _tmp4);
                vst1q_f16(tmp[5][m], _tmp5);
                vst1q_f16(tmp[6][m], _tmp6);
                vst1q_f16(tmp[7][m], _tmp7);

                r0 += w * elempack;
            }

            for (int m = 0; m < 8; ++m) {
                const float16x8_t _r0 = vld1q_f16(tmp[m][0]);
                const float16x8_t _r1 = vld1q_f16(tmp[m][1]);
                const float16x8_t _r2 = vld1q_f16(tmp[m][2]);
                const float16x8_t _r3 = vld1q_f16(tmp[m][3]);
                const float16x8_t _r4 = vld1q_f16(tmp[m][4]);
                const float16x8_t _r5 = vld1q_f16(tmp[m][5]);
                const float16x8_t _r6 = vld1q_f16(tmp[m][6]);
                const float16x8_t _r7 = vld1q_f16(tmp[m][7]);

                const float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6), _r4, _coeffs, 1);
                const float16x8_t _tmp12b = vfmaq_laneq_f16(vaddq_f16(_r1, _r5), _r3, _coeffs, 1);
                const float16x8_t _tmp34a = vfmaq_laneq_f16(vfmaq_laneq_f16(_r6, _r2, _coeffs, 3), _r4, _coeffs, 2);
                const float16x8_t _tmp34b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 5), _r3, _coeffs, 4), _r5, _coeffs, 6);
                const float16x8_t _tmp56a = vfmaq_laneq_f16(_r6, vfmaq_laneq_f16(_r2, _r4, _coeffs, 2), _coeffs, 7);
                const float16x8_t _tmp56b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 6), _r3, _coeffs, 4), _r5, _coeffs, 5);

                scatter_vec_to_bt(vfmaq_laneq_f16(vsubq_f16(_r0, _r6), vsubq_f16(_r4, _r2), _coeffs, 0), bt, b_to_bt, max_jj, kk, m * 8 + 0, jj);
                scatter_vec_to_bt(vaddq_f16(_tmp12a, _tmp12b), bt, b_to_bt, max_jj, kk, m * 8 + 1, jj);
                scatter_vec_to_bt(vsubq_f16(_tmp12a, _tmp12b), bt, b_to_bt, max_jj, kk, m * 8 + 2, jj);
                scatter_vec_to_bt(vaddq_f16(_tmp34a, _tmp34b), bt, b_to_bt, max_jj, kk, m * 8 + 3, jj);
                scatter_vec_to_bt(vsubq_f16(_tmp34a, _tmp34b), bt, b_to_bt, max_jj, kk, m * 8 + 4, jj);
                scatter_vec_to_bt(vaddq_f16(_tmp56a, _tmp56b), bt, b_to_bt, max_jj, kk, m * 8 + 5, jj);
                scatter_vec_to_bt(vsubq_f16(_tmp56a, _tmp56b), bt, b_to_bt, max_jj, kk, m * 8 + 6, jj);
                scatter_vec_to_bt(vfmaq_laneq_f16(vsubq_f16(_r7, _r1), vsubq_f16(_r3, _r5), _coeffs, 0), bt, b_to_bt, max_jj, kk, m * 8 + 7, jj);
            }
        }
    }
}

void pack_local_block_8lanes(const unsigned short* block, __fp16* bt, int max_jj, int max_kk, int bt_w, int jj0, int jj_block, int kk) {
    for (int b = 0; b < kWinogradBatch; ++b) {
        const unsigned short* p0 = block + static_cast<size_t>(b) * jj_block * 8;
        unsigned short* pp = reinterpret_cast<unsigned short*>(bt) + static_cast<size_t>(b) * bt_w
                           + static_cast<size_t>(jj0) * max_kk + static_cast<size_t>(kk) * jj_block;

        if (jj_block == 12) {
            const uint16x8x4_t _r0 = vld4q_u16(p0);
            const uint16x8x4_t _r1 = vld4q_u16(p0 + 32);
            const uint16x8x4_t _r2 = vld4q_u16(p0 + 64);
            const uint16x8x2_t _r04lm = vuzpq_u16(_r0.val[0], _r1.val[0]);
            const uint16x8x2_t _r15lm = vuzpq_u16(_r0.val[1], _r1.val[1]);
            const uint16x8x2_t _r26lm = vuzpq_u16(_r0.val[2], _r1.val[2]);
            const uint16x8x2_t _r37lm = vuzpq_u16(_r0.val[3], _r1.val[3]);
            const uint16x8x2_t _r0145h = vuzpq_u16(_r2.val[0], _r2.val[1]);
            const uint16x8x2_t _r2367h = vuzpq_u16(_r2.val[2], _r2.val[3]);
            vst1q_u16(pp, _r04lm.val[0]);
            vst1_u16(pp + 8, vget_low_u16(_r0145h.val[0]));
            vst1q_u16(pp + 12, _r15lm.val[0]);
            vst1_u16(pp + 20, vget_high_u16(_r0145h.val[0]));
            vst1q_u16(pp + 24, _r26lm.val[0]);
            vst1_u16(pp + 32, vget_low_u16(_r2367h.val[0]));
            vst1q_u16(pp + 36, _r37lm.val[0]);
            vst1_u16(pp + 44, vget_high_u16(_r2367h.val[0]));
            vst1q_u16(pp + 48, _r04lm.val[1]);
            vst1_u16(pp + 56, vget_low_u16(_r0145h.val[1]));
            vst1q_u16(pp + 60, _r15lm.val[1]);
            vst1_u16(pp + 68, vget_high_u16(_r0145h.val[1]));
            vst1q_u16(pp + 72, _r26lm.val[1]);
            vst1_u16(pp + 80, vget_low_u16(_r2367h.val[1]));
            vst1q_u16(pp + 84, _r37lm.val[1]);
            vst1_u16(pp + 92, vget_high_u16(_r2367h.val[1]));
        } else if (jj_block == 8) {
            const uint16x8x4_t _r0 = vld4q_u16(p0);
            const uint16x8x4_t _r1 = vld4q_u16(p0 + 32);
            const uint16x8x2_t _r04 = vuzpq_u16(_r0.val[0], _r1.val[0]);
            const uint16x8x2_t _r15 = vuzpq_u16(_r0.val[1], _r1.val[1]);
            const uint16x8x2_t _r26 = vuzpq_u16(_r0.val[2], _r1.val[2]);
            const uint16x8x2_t _r37 = vuzpq_u16(_r0.val[3], _r1.val[3]);
            vst1q_u16(pp, _r04.val[0]);
            vst1q_u16(pp + 8, _r15.val[0]);
            vst1q_u16(pp + 16, _r26.val[0]);
            vst1q_u16(pp + 24, _r37.val[0]);
            vst1q_u16(pp + 32, _r04.val[1]);
            vst1q_u16(pp + 40, _r15.val[1]);
            vst1q_u16(pp + 48, _r26.val[1]);
            vst1q_u16(pp + 56, _r37.val[1]);
        } else if (jj_block == 4) {
            uint16x8x4_t _r0;
            _r0.val[0] = vld1q_u16(p0);
            _r0.val[1] = vld1q_u16(p0 + 8);
            _r0.val[2] = vld1q_u16(p0 + 16);
            _r0.val[3] = vld1q_u16(p0 + 24);
            vst4q_u16(pp, _r0);
        } else if (jj_block == 2) {
            uint16x8x2_t _r0;
            _r0.val[0] = vld1q_u16(p0);
            _r0.val[1] = vld1q_u16(p0 + 8);
            vst2q_u16(pp, _r0);
        } else {
            const uint16x8_t _r0 = vld1q_u16(p0);
            vst1q_u16(pp, _r0);
        }
    }
}

void append_jj_blocks(int max_jj, std::vector<int>& starts, std::vector<int>& blocks) {
    int jj = 0;
    for (; jj + 11 < max_jj; jj += 12) {
        starts.push_back(jj);
        blocks.push_back(12);
    }
    for (; jj + 7 < max_jj; jj += 8) {
        starts.push_back(jj);
        blocks.push_back(8);
    }
    for (; jj + 3 < max_jj; jj += 4) {
        starts.push_back(jj);
        blocks.push_back(4);
    }
    for (; jj + 1 < max_jj; jj += 2) {
        starts.push_back(jj);
        blocks.push_back(2);
    }
    for (; jj < max_jj; jj++) {
        starts.push_back(jj);
        blocks.push_back(1);
    }
}

void transform_input_blocked_local_pack8(const ncnn::Mat& bottom_blob, ncnn::Mat& BT, int j, int max_jj, int k, int max_kk, int nT) {
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int elempack = bottom_blob.elempack;
    if (elempack != 8 || max_kk % 8 != 0) {
        throw std::runtime_error("blocked prototype supports elempack=8 and max_kk multiple of 8 only");
    }
    const int w_tiles = (w + 3) / 6;
    const int groups = max_kk / 8;
    __fp16* bt = reinterpret_cast<__fp16*>(static_cast<void*>(BT));

    std::vector<int> jj_starts;
    std::vector<int> jj_blocks;
    append_jj_blocks(max_jj, jj_starts, jj_blocks);
    const int block_count = static_cast<int>(jj_starts.size());
    const int tasks = groups * block_count;

    #pragma omp parallel for num_threads(nT) schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int ppkk = task / block_count;
        const int bi = task % block_count;
        const int kk = ppkk * 8;
        const int jj0 = jj_starts[bi];
        const int jj_block = jj_blocks[bi];

        alignas(16) unsigned short block[64 * 12 * 8];
        const __fp16 coeffs[8] = {5.25f, -4.25f, -1.25f, 0.25f, -2.5f, 0.5f, 2.f, 4.f};
        const float16x8_t _coeffs = vld1q_f16(coeffs);

        for (int jjb = 0; jjb < jj_block; ++jjb) {
            const int jj = jj0 + jjb;
            const int ti = (j + jj) / w_tiles;
            const int tj = (j + jj) % w_tiles;
            const __fp16* r0 = bottom_blob.channel((k + kk) / elempack).row<const __fp16>(ti * 6) + (tj * 6) * elempack;

            alignas(16) __fp16 tmp[8][8][8];
            for (int m = 0; m < 8; ++m) {
                float16x8_t _r0 = vdupq_n_f16(0.f);
                float16x8_t _r1 = vdupq_n_f16(0.f);
                float16x8_t _r2 = vdupq_n_f16(0.f);
                float16x8_t _r3 = vdupq_n_f16(0.f);
                float16x8_t _r4 = vdupq_n_f16(0.f);
                float16x8_t _r5 = vdupq_n_f16(0.f);
                float16x8_t _r6 = vdupq_n_f16(0.f);
                float16x8_t _r7 = vdupq_n_f16(0.f);

                if (ti * 6 + m < h) {
                    _r0 = vld1q_f16(r0);
                    if (tj * 6 + 1 < w) _r1 = vld1q_f16(r0 + 8);
                    if (tj * 6 + 2 < w) _r2 = vld1q_f16(r0 + 16);
                    if (tj * 6 + 3 < w) _r3 = vld1q_f16(r0 + 24);
                    if (tj * 6 + 4 < w) _r4 = vld1q_f16(r0 + 32);
                    if (tj * 6 + 5 < w) _r5 = vld1q_f16(r0 + 40);
                    if (tj * 6 + 6 < w) _r6 = vld1q_f16(r0 + 48);
                    if (tj * 6 + 7 < w) _r7 = vld1q_f16(r0 + 56);
                }

                const float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6), _r4, _coeffs, 1);
                const float16x8_t _tmp12b = vfmaq_laneq_f16(vaddq_f16(_r1, _r5), _r3, _coeffs, 1);
                const float16x8_t _tmp34a = vfmaq_laneq_f16(vfmaq_laneq_f16(_r6, _r2, _coeffs, 3), _r4, _coeffs, 2);
                const float16x8_t _tmp34b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 5), _r3, _coeffs, 4), _r5, _coeffs, 6);
                const float16x8_t _tmp56a = vfmaq_laneq_f16(_r6, vfmaq_laneq_f16(_r2, _r4, _coeffs, 2), _coeffs, 7);
                const float16x8_t _tmp56b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 6), _r3, _coeffs, 4), _r5, _coeffs, 5);

                const float16x8_t _tmp0 = vfmaq_laneq_f16(vsubq_f16(_r0, _r6), vsubq_f16(_r4, _r2), _coeffs, 0);
                const float16x8_t _tmp1 = vaddq_f16(_tmp12a, _tmp12b);
                const float16x8_t _tmp2 = vsubq_f16(_tmp12a, _tmp12b);
                const float16x8_t _tmp3 = vaddq_f16(_tmp34a, _tmp34b);
                const float16x8_t _tmp4 = vsubq_f16(_tmp34a, _tmp34b);
                const float16x8_t _tmp5 = vaddq_f16(_tmp56a, _tmp56b);
                const float16x8_t _tmp6 = vsubq_f16(_tmp56a, _tmp56b);
                const float16x8_t _tmp7 = vfmaq_laneq_f16(vsubq_f16(_r7, _r1), vsubq_f16(_r3, _r5), _coeffs, 0);

                vst1q_f16(tmp[0][m], _tmp0);
                vst1q_f16(tmp[1][m], _tmp1);
                vst1q_f16(tmp[2][m], _tmp2);
                vst1q_f16(tmp[3][m], _tmp3);
                vst1q_f16(tmp[4][m], _tmp4);
                vst1q_f16(tmp[5][m], _tmp5);
                vst1q_f16(tmp[6][m], _tmp6);
                vst1q_f16(tmp[7][m], _tmp7);

                r0 += w * elempack;
            }

            for (int m = 0; m < 8; ++m) {
                const float16x8_t _r0 = vld1q_f16(tmp[m][0]);
                const float16x8_t _r1 = vld1q_f16(tmp[m][1]);
                const float16x8_t _r2 = vld1q_f16(tmp[m][2]);
                const float16x8_t _r3 = vld1q_f16(tmp[m][3]);
                const float16x8_t _r4 = vld1q_f16(tmp[m][4]);
                const float16x8_t _r5 = vld1q_f16(tmp[m][5]);
                const float16x8_t _r6 = vld1q_f16(tmp[m][6]);
                const float16x8_t _r7 = vld1q_f16(tmp[m][7]);

                const float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6), _r4, _coeffs, 1);
                const float16x8_t _tmp12b = vfmaq_laneq_f16(vaddq_f16(_r1, _r5), _r3, _coeffs, 1);
                const float16x8_t _tmp34a = vfmaq_laneq_f16(vfmaq_laneq_f16(_r6, _r2, _coeffs, 3), _r4, _coeffs, 2);
                const float16x8_t _tmp34b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 5), _r3, _coeffs, 4), _r5, _coeffs, 6);
                const float16x8_t _tmp56a = vfmaq_laneq_f16(_r6, vfmaq_laneq_f16(_r2, _r4, _coeffs, 2), _coeffs, 7);
                const float16x8_t _tmp56b = vfmaq_laneq_f16(vfmaq_laneq_f16(vmulq_laneq_f16(_r1, _coeffs, 6), _r3, _coeffs, 4), _r5, _coeffs, 5);

                __fp16* dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 0) * jj_block + jjb) * 8;
                vst1q_f16(dst, vfmaq_laneq_f16(vsubq_f16(_r0, _r6), vsubq_f16(_r4, _r2), _coeffs, 0));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 1) * jj_block + jjb) * 8;
                vst1q_f16(dst, vaddq_f16(_tmp12a, _tmp12b));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 2) * jj_block + jjb) * 8;
                vst1q_f16(dst, vsubq_f16(_tmp12a, _tmp12b));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 3) * jj_block + jjb) * 8;
                vst1q_f16(dst, vaddq_f16(_tmp34a, _tmp34b));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 4) * jj_block + jjb) * 8;
                vst1q_f16(dst, vsubq_f16(_tmp34a, _tmp34b));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 5) * jj_block + jjb) * 8;
                vst1q_f16(dst, vaddq_f16(_tmp56a, _tmp56b));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 6) * jj_block + jjb) * 8;
                vst1q_f16(dst, vsubq_f16(_tmp56a, _tmp56b));
                dst = reinterpret_cast<__fp16*>(block) + (static_cast<size_t>(m * 8 + 7) * jj_block + jjb) * 8;
                vst1q_f16(dst, vfmaq_laneq_f16(vsubq_f16(_r7, _r1), vsubq_f16(_r3, _r5), _coeffs, 0));
            }
        }

        pack_local_block_8lanes(block, bt, max_jj, max_kk, BT.w, jj0, jj_block, kk);
    }
}

ncnn::Mat make_bt_tile(const Shape& s) {
    return ncnn::Mat(s.max_kk * s.max_jj, kWinogradBatch, static_cast<size_t>(2u));
}

double run_baseline_once(const ncnn::Mat& bottom, ncnn::Mat& B, ncnn::Mat& BT, const Shape& s, int threads, float& checksum) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    ncnn::conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom, B, 0, s.max_jj, 0, s.max_kk, threads);
    ncnn::conv3x3s1_winograd_transpose_pack_B_tile_fp16(B, BT, kWinogradBatch, s.max_jj, s.max_kk, threads);
    const auto t1 = std::chrono::high_resolution_clock::now();
    const __fp16* ptr = reinterpret_cast<const __fp16*>(static_cast<const void*>(BT));
    const size_t n = static_cast<size_t>(s.max_jj) * s.max_kk * kWinogradBatch;
    const size_t step = std::max<size_t>(1, n / 1024);
    float sum = 0.0f;
    for (size_t i = 0; i < n; i += step) {
        sum += static_cast<float>(ptr[i]);
    }
    checksum += sum * 1e-7f;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double run_fused_once(const ncnn::Mat& bottom, ncnn::Mat& BT, const Shape& s, const std::vector<size_t>& b_to_bt, int threads, float& checksum) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    transform_input_fused_scatter_pack8(bottom, BT, 0, s.max_jj, 0, s.max_kk, b_to_bt, threads);
    const auto t1 = std::chrono::high_resolution_clock::now();
    const __fp16* ptr = reinterpret_cast<const __fp16*>(static_cast<const void*>(BT));
    const size_t n = static_cast<size_t>(s.max_jj) * s.max_kk * kWinogradBatch;
    const size_t step = std::max<size_t>(1, n / 1024);
    float sum = 0.0f;
    for (size_t i = 0; i < n; i += step) {
        sum += static_cast<float>(ptr[i]);
    }
    checksum += sum * 1e-7f;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double run_blocked_once(const ncnn::Mat& bottom, ncnn::Mat& BT, const Shape& s, int threads, float& checksum) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    transform_input_blocked_local_pack8(bottom, BT, 0, s.max_jj, 0, s.max_kk, threads);
    const auto t1 = std::chrono::high_resolution_clock::now();
    const __fp16* ptr = reinterpret_cast<const __fp16*>(static_cast<const void*>(BT));
    const size_t n = static_cast<size_t>(s.max_jj) * s.max_kk * kWinogradBatch;
    const size_t step = std::max<size_t>(1, n / 1024);
    float sum = 0.0f;
    for (size_t i = 0; i < n; i += step) {
        sum += static_cast<float>(ptr[i]);
    }
    checksum += sum * 1e-7f;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

Stats bench_baseline(const Shape& s, int threads, int warmup, int runs, float& checksum, ncnn::Mat* final_bt) {
    ncnn::Mat bottom = make_bottom_blob(s);
    ncnn::Mat B(static_cast<size_t>(s.max_jj) * kWinogradBatch * s.max_kk, static_cast<size_t>(2u));
    ncnn::Mat BT = make_bt_tile(s);
    for (int i = 0; i < warmup; ++i) {
        run_baseline_once(bottom, B, BT, s, threads, checksum);
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_baseline_once(bottom, B, BT, s, threads, checksum));
    }
    if (final_bt) {
        *final_bt = BT.clone();
    }
    return summarize(values);
}

Stats bench_fused(const Shape& s, int threads, int warmup, int runs, float& checksum, ncnn::Mat* final_bt) {
    ncnn::Mat bottom = make_bottom_blob(s);
    ncnn::Mat BT = make_bt_tile(s);
    std::vector<size_t> b_to_bt = make_b_to_bt_map(s.max_jj, s.max_kk);
    for (int i = 0; i < warmup; ++i) {
        run_fused_once(bottom, BT, s, b_to_bt, threads, checksum);
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_fused_once(bottom, BT, s, b_to_bt, threads, checksum));
    }
    if (final_bt) {
        *final_bt = BT.clone();
    }
    return summarize(values);
}

Stats bench_blocked(const Shape& s, int threads, int warmup, int runs, float& checksum, ncnn::Mat* final_bt) {
    ncnn::Mat bottom = make_bottom_blob(s);
    ncnn::Mat BT = make_bt_tile(s);
    for (int i = 0; i < warmup; ++i) {
        run_blocked_once(bottom, BT, s, threads, checksum);
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_blocked_once(bottom, BT, s, threads, checksum));
    }
    if (final_bt) {
        *final_bt = BT.clone();
    }
    return summarize(values);
}

DiffStats diff_bt(const ncnn::Mat& a, const ncnn::Mat& b, size_t n) {
    const __fp16* pa = reinterpret_cast<const __fp16*>(static_cast<const void*>(a));
    const __fp16* pb = reinterpret_cast<const __fp16*>(static_cast<const void*>(b));
    DiffStats d;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = static_cast<double>(static_cast<float>(pa[i]));
        const double db = static_cast<double>(static_cast<float>(pb[i]));
        const double e = std::abs(da - db);
        d.max_abs = std::max(d.max_abs, e);
        sum += e;
        if (e != 0.0) {
            d.mismatches_gt_0 += 1;
        }
    }
    d.mean_abs = n ? sum / static_cast<double>(n) : 0.0;
    return d;
}

double mbytes_intermediate(const Shape& s) {
    return static_cast<double>(s.max_jj) * kWinogradBatch * s.max_kk * 2.0 / (1024.0 * 1024.0);
}

void print_stats_json(const Stats& s) {
    std::cout << "\"mean_ms\": " << s.mean
              << ", \"p50_ms\": " << s.p50
              << ", \"p95_ms\": " << s.p95
              << ", \"min_ms\": " << s.min
              << ", \"max_ms\": " << s.max;
}

} // namespace

int main(int argc, char** argv) {
#if !(__ARM_NEON && __ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    std::cerr << "This benchmark requires AArch64 NEON fp16 vector arithmetic.\n";
    return 2;
#else
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int warmup = int_arg(argc, argv, "--warmup", 5);
    const int runs = int_arg(argc, argv, "--runs", 30);
    const std::string shape_filter = string_arg(argc, argv, "--shape", "");

    const std::vector<Shape> shapes = {
        {"w82_h82_c64_n196_k64", 82, 82, 64, 196, 64},
        {"w22_h22_c64_n16_k64", 22, 22, 64, 16, 64},
        {"w162_h162_c16_n729_k16", 162, 162, 16, 729, 16},
        {"w82_h82_c32_n196_k32", 82, 82, 32, 196, 32},
        {"w42_h42_c64_n49_k64", 42, 42, 64, 49, 64},
    };

    float checksum = 0.0f;
    std::cout << "{\n";
    std::cout << "  \"threads\": " << threads << ",\n";
    std::cout << "  \"warmup\": " << warmup << ",\n";
    std::cout << "  \"runs\": " << runs << ",\n";
    std::cout << "  \"rows\": [\n";
    bool first = true;
    for (const Shape& s : shapes) {
        if (!shape_filter.empty() && shape_filter != s.name) {
            continue;
        }
        ncnn::Mat baseline_bt;
        ncnn::Mat fused_bt;
        ncnn::Mat blocked_bt;
        const Stats baseline = bench_baseline(s, threads, warmup, runs, checksum, &baseline_bt);
        const Stats fused = bench_fused(s, threads, warmup, runs, checksum, &fused_bt);
        const Stats blocked = bench_blocked(s, threads, warmup, runs, checksum, &blocked_bt);
        const size_t n = static_cast<size_t>(s.max_jj) * s.max_kk * kWinogradBatch;
        const DiffStats diff = diff_bt(baseline_bt, fused_bt, n);
        const DiffStats blocked_diff = diff_bt(baseline_bt, blocked_bt, n);
        const double speedup = fused.mean > 0.0 ? baseline.mean / fused.mean : 0.0;
        const double blocked_speedup = blocked.mean > 0.0 ? baseline.mean / blocked.mean : 0.0;

        if (!first) {
            std::cout << ",\n";
        }
        first = false;
        std::cout << "    {\n";
        std::cout << "      \"name\": \"" << s.name << "\",\n";
        std::cout << "      \"w\": " << s.w << ", \"h\": " << s.h << ", \"in_c\": " << s.in_c
                  << ", \"max_jj\": " << s.max_jj << ", \"max_kk\": " << s.max_kk << ",\n";
        std::cout << "      \"b_tile_mbytes\": " << mbytes_intermediate(s) << ",\n";
        std::cout << "      \"baseline_transform_pack\": {";
        print_stats_json(baseline);
        std::cout << "},\n";
        std::cout << "      \"fused_scatter\": {";
        print_stats_json(fused);
        std::cout << "},\n";
        std::cout << "      \"blocked_local_pack\": {";
        print_stats_json(blocked);
        std::cout << "},\n";
        std::cout << "      \"speedup_fused_vs_baseline\": " << speedup << ",\n";
        std::cout << "      \"speedup_blocked_vs_baseline\": " << blocked_speedup << ",\n";
        std::cout << "      \"max_abs_error\": " << diff.max_abs << ",\n";
        std::cout << "      \"mean_abs_error\": " << diff.mean_abs << ",\n";
        std::cout << "      \"mismatches_gt_0\": " << diff.mismatches_gt_0 << ",\n";
        std::cout << "      \"blocked_max_abs_error\": " << blocked_diff.max_abs << ",\n";
        std::cout << "      \"blocked_mean_abs_error\": " << blocked_diff.mean_abs << ",\n";
        std::cout << "      \"blocked_mismatches_gt_0\": " << blocked_diff.mismatches_gt_0 << "\n";
        std::cout << "    }";
    }
    std::cout << "\n  ],\n";
    std::cout << "  \"checksum\": " << checksum << "\n";
    std::cout << "}\n";
    return 0;
#endif
}

