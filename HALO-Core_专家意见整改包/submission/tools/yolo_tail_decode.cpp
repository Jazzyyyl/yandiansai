#include "yolo_tail_decode.h"
#include "phytium_fast_math.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PHYTIUM_HAS_NEON 1
#else
#define PHYTIUM_HAS_NEON 0
#endif

namespace phytium {

namespace {

struct Anchor {
    float x = 0.0f;
    float y = 0.0f;
    float stride = 8.0f;
};

float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

float exact_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

enum class ScoreSigmoidBackend {
    Exact,
    Rank,
    Poly5,
    AorAdvsimd,
};

enum class DflExpBackend {
    Exact,
    BitApprox,
    AorAdvsimd,
    AorLib,
};

ScoreSigmoidBackend score_sigmoid_backend() {
    static const ScoreSigmoidBackend backend = []() {
        const char* value = std::getenv("PHYTIUM_SCORE_SIGMOID_BACKEND");
        if (value && *value) {
            if (std::strcmp(value, "rank") == 0 || std::strcmp(value, "fast") == 0) {
                return ScoreSigmoidBackend::Rank;
            }
            if (std::strcmp(value, "poly") == 0 || std::strcmp(value, "poly5") == 0) {
                return ScoreSigmoidBackend::Poly5;
            }
            if (std::strcmp(value, "aor") == 0 || std::strcmp(value, "advsimd") == 0) {
                return ScoreSigmoidBackend::AorAdvsimd;
            }
            return ScoreSigmoidBackend::Exact;
        }
        value = std::getenv("PHYTIUM_ENABLE_FAST_SCORE_SIGMOID");
        if (value && std::strcmp(value, "0") != 0) {
            return ScoreSigmoidBackend::Rank;
        }
        return ScoreSigmoidBackend::Exact;
    }();
    return backend;
}

bool fast_score_sigmoid_enabled() {
    return score_sigmoid_backend() != ScoreSigmoidBackend::Exact;
}

float fast_rank_sigmoid(float x) {
    return fastmath::sigmoid_rank(x);
}

float score_sigmoid(float x) {
    const ScoreSigmoidBackend backend = score_sigmoid_backend();
    if (backend == ScoreSigmoidBackend::Rank) {
        return fast_rank_sigmoid(x);
    }
    if (backend == ScoreSigmoidBackend::Poly5) {
        return fastmath::sigmoid_poly5(x);
    }
    // AOR sigmoid is only a vector hot-path optimization in this decoder.
    // Scalar fallback stays exact to avoid threshold drift on tail lanes.
    return exact_sigmoid(x);
}

DflExpBackend dfl_exp_backend() {
    static const DflExpBackend backend = []() {
        const char* value = std::getenv("PHYTIUM_DFL_EXP_BACKEND");
        if (value && *value) {
            if (std::strcmp(value, "bit") == 0 || std::strcmp(value, "fast") == 0 || std::strcmp(value, "approx") == 0) {
                return DflExpBackend::BitApprox;
            }
            if (std::strcmp(value, "aor") == 0 || std::strcmp(value, "advsimd") == 0) {
                return DflExpBackend::AorAdvsimd;
            }
            if (std::strcmp(value, "aorlib") == 0 || std::strcmp(value, "official_aor") == 0 || std::strcmp(value, "mathlib") == 0) {
                return DflExpBackend::AorLib;
            }
            return DflExpBackend::Exact;
        }
        value = std::getenv("PHYTIUM_ENABLE_FAST_DFL_EXP");
        if (value && std::strcmp(value, "0") != 0) {
            return DflExpBackend::BitApprox;
        }
        return DflExpBackend::Exact;
    }();
    return backend;
}

bool fast_dfl_exp_enabled() {
    return dfl_exp_backend() != DflExpBackend::Exact;
}

float fast_exp_approx(float x) {
    return fastmath::bit_expf_neg_clamped(x);
}

float dfl_exp(float x) {
    if (dfl_exp_backend() == DflExpBackend::BitApprox) {
        return fast_exp_approx(x);
    }
    return std::exp(x);
}

#if PHYTIUM_HAS_NEON
float32x4_t dfl_exp4_backend(float32x4_t x) {
    const DflExpBackend backend = dfl_exp_backend();
    if (backend == DflExpBackend::BitApprox) {
        return fastmath::bit_expf4_neg_clamped(x);
    }
    if (backend == DflExpBackend::AorAdvsimd) {
        return fastmath::aor_expf4_neg_clamped(x);
    }
    if (backend == DflExpBackend::AorLib) {
        return fastmath::aorlib_expf4(x);
    }
    float tmp[4];
    vst1q_f32(tmp, x);
    for (int lane = 0; lane < 4; ++lane) {
        tmp[lane] = std::exp(tmp[lane]);
    }
    return vld1q_f32(tmp);
}
#endif

void score_sigmoid4(const float logits[4], float scores[4]) {
#if PHYTIUM_HAS_NEON
    const ScoreSigmoidBackend backend = score_sigmoid_backend();
    if (backend != ScoreSigmoidBackend::Exact) {
        const float32x4_t x = vld1q_f32(logits);
        float32x4_t out = vdupq_n_f32(0.0f);
        if (backend == ScoreSigmoidBackend::Rank) {
            out = fastmath::sigmoid_rank4(x);
        } else if (backend == ScoreSigmoidBackend::Poly5) {
            out = fastmath::sigmoid_poly5_4(x);
        } else {
            out = fastmath::sigmoid_aor4(x);
        }
        vst1q_f32(scores, out);
        return;
    }
#endif
    for (int lane = 0; lane < 4; ++lane) {
        scores[lane] = score_sigmoid(logits[lane]);
    }
}

float mat_feature(const ncnn::Mat& mat, int anchor, int feature) {
    const float* ptr = static_cast<const float*>(mat);
    return ptr[static_cast<size_t>(feature) * mat.w + anchor];
}

int flattened_feature_count(const ncnn::Mat& mat) {
    if (mat.dims == 2) {
        return mat.h;
    }
    if (mat.dims == 3) {
        return mat.h * mat.c;
    }
    return 0;
}

bool anchor_block4_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_DISABLE_ANCHOR_BLOCK4");
        return !(value && std::strcmp(value, "0") != 0);
    }();
    return enabled;
}

bool anchor_block8_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_ANCHOR_BLOCK8");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool anchor_block16_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_ANCHOR_BLOCK16");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool anchor_block4_dfl_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

int anchor_block4_dfl_min_pass() {
    static const int min_pass = []() {
        const char* value = std::getenv("PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS");
        if (!value || std::strcmp(value, "") == 0) {
            return 2;
        }
        const int parsed = std::atoi(value);
        return std::max(1, std::min(parsed, 4));
    }();
    return min_pass;
}

bool candidate_compact_dfl_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool candidate_batch_dfl_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

struct DecodeCandidate {
    int anchor = 0;
    float best_logit = -std::numeric_limits<float>::infinity();
    int class_id = 0;
};

bool candidate_higher_score(const DecodeCandidate& a, const DecodeCandidate& b) {
    if (a.best_logit == b.best_logit) {
        return a.anchor < b.anchor;
    }
    return a.best_logit > b.best_logit;
}

bool candidate_lower_score(const DecodeCandidate& a, const DecodeCandidate& b) {
    if (a.best_logit == b.best_logit) {
        return a.anchor > b.anchor;
    }
    return a.best_logit < b.best_logit;
}

int pre_dfl_topk_limit() {
    static const int limit = []() {
        const char* value = std::getenv("PHYTIUM_PRE_DFL_TOPK");
        if (!value || std::strcmp(value, "") == 0) {
            value = std::getenv("PHYTIUM_CANDIDATE_TOPK");
        }
        if (!value || std::strcmp(value, "") == 0) {
            return 0;
        }
        return std::max(0, std::atoi(value));
    }();
    return limit;
}

bool streaming_pre_dfl_topk_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_STREAMING_PRE_DFL_TOPK");
        if (!value || std::strcmp(value, "") == 0) {
            value = std::getenv("PHYTIUM_STREAMING_PRE_DFL_TOPK");
        }
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool streaming_pre_dfl_heap_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_STREAMING_PRE_DFL_TOPK_HEAP");
        if (!value || std::strcmp(value, "") == 0) {
            value = std::getenv("PHYTIUM_ENABLE_STREAMING_PRE_DFL_HEAP");
        }
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void append_decode_candidate_heap(std::vector<DecodeCandidate>& candidates, const DecodeCandidate& candidate, int streaming_topk_limit) {
    if (streaming_topk_limit <= 0) {
        candidates.push_back(candidate);
        return;
    }
    if (static_cast<int>(candidates.size()) < streaming_topk_limit) {
        candidates.push_back(candidate);
        std::push_heap(candidates.begin(), candidates.end(), candidate_higher_score);
        return;
    }
    if (!candidates.empty() && candidate_higher_score(candidate, candidates.front())) {
        std::pop_heap(candidates.begin(), candidates.end(), candidate_higher_score);
        candidates.back() = candidate;
        std::push_heap(candidates.begin(), candidates.end(), candidate_higher_score);
    }
}

void append_decode_candidate(std::vector<DecodeCandidate>& candidates, const DecodeCandidate& candidate, int streaming_topk_limit) {
    if (streaming_topk_limit <= 0) {
        candidates.push_back(candidate);
        return;
    }
    if (streaming_pre_dfl_heap_enabled()) {
        append_decode_candidate_heap(candidates, candidate, streaming_topk_limit);
        return;
    }
    if (static_cast<int>(candidates.size()) < streaming_topk_limit) {
        candidates.push_back(candidate);
        return;
    }
    size_t worst_index = 0;
    for (size_t i = 1; i < candidates.size(); ++i) {
        if (candidate_lower_score(candidates[i], candidates[worst_index])) {
            worst_index = i;
        }
    }
    if (candidate_higher_score(candidate, candidates[worst_index])) {
        candidates[worst_index] = candidate;
    }
}

void prune_pre_dfl_topk(std::vector<DecodeCandidate>& candidates) {
    const int limit = pre_dfl_topk_limit();
    if (limit <= 0 || static_cast<int>(candidates.size()) <= limit) {
        return;
    }
    auto cut = candidates.begin() + limit;
    std::nth_element(candidates.begin(), cut, candidates.end(), candidate_higher_score);
    candidates.resize(static_cast<size_t>(limit));
    std::sort(candidates.begin(), candidates.end(), candidate_higher_score);
}

void best_class4_feature_major(
    const ncnn::Mat& mat,
    int anchor_base,
    int class_offset,
    int classes,
    float best_logits[4],
    int class_ids[4]
) {
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
#if PHYTIUM_HAS_NEON
    float32x4_t best_v = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int32x4_t class_v = vdupq_n_s32(0);
    for (int c = 0; c < classes; ++c) {
        const float32x4_t logits = vld1q_f32(ptr + static_cast<size_t>(class_offset + c) * anchors + anchor_base);
        const uint32x4_t mask = vcgtq_f32(logits, best_v);
        best_v = vbslq_f32(mask, logits, best_v);
        class_v = vbslq_s32(mask, vdupq_n_s32(c), class_v);
    }
    vst1q_f32(best_logits, best_v);
    vst1q_s32(class_ids, class_v);
#else
    for (int lane = 0; lane < 4; ++lane) {
        class_ids[lane] = 0;
        best_logits[lane] = -std::numeric_limits<float>::infinity();
    }
    for (int c = 0; c < classes; ++c) {
        const float* logits = ptr + static_cast<size_t>(class_offset + c) * anchors + anchor_base;
        for (int lane = 0; lane < 4; ++lane) {
            if (logits[lane] > best_logits[lane]) {
                best_logits[lane] = logits[lane];
                class_ids[lane] = c;
            }
        }
    }
#endif
}

void best_class8_feature_major(
    const ncnn::Mat& mat,
    int anchor_base,
    int class_offset,
    int classes,
    float best_logits[8],
    int class_ids[8]
) {
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
#if PHYTIUM_HAS_NEON
    float32x4_t best0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t best1 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int32x4_t class0 = vdupq_n_s32(0);
    int32x4_t class1 = vdupq_n_s32(0);
    for (int c = 0; c < classes; ++c) {
        const float* row = ptr + static_cast<size_t>(class_offset + c) * anchors + anchor_base;
        const float32x4_t logits0 = vld1q_f32(row);
        const float32x4_t logits1 = vld1q_f32(row + 4);
        const int32x4_t cid = vdupq_n_s32(c);
        const uint32x4_t mask0 = vcgtq_f32(logits0, best0);
        const uint32x4_t mask1 = vcgtq_f32(logits1, best1);
        best0 = vbslq_f32(mask0, logits0, best0);
        best1 = vbslq_f32(mask1, logits1, best1);
        class0 = vbslq_s32(mask0, cid, class0);
        class1 = vbslq_s32(mask1, cid, class1);
    }
    vst1q_f32(best_logits, best0);
    vst1q_f32(best_logits + 4, best1);
    vst1q_s32(class_ids, class0);
    vst1q_s32(class_ids + 4, class1);
#else
    best_class4_feature_major(mat, anchor_base, class_offset, classes, best_logits, class_ids);
    best_class4_feature_major(mat, anchor_base + 4, class_offset, classes, best_logits + 4, class_ids + 4);
#endif
}

void best_class16_feature_major(
    const ncnn::Mat& mat,
    int anchor_base,
    int class_offset,
    int classes,
    float best_logits[16],
    int class_ids[16]
) {
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
#if PHYTIUM_HAS_NEON
    float32x4_t best0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t best1 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t best2 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t best3 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int32x4_t class0 = vdupq_n_s32(0);
    int32x4_t class1 = vdupq_n_s32(0);
    int32x4_t class2 = vdupq_n_s32(0);
    int32x4_t class3 = vdupq_n_s32(0);
    for (int c = 0; c < classes; ++c) {
        const float* row = ptr + static_cast<size_t>(class_offset + c) * anchors + anchor_base;
        const float32x4_t logits0 = vld1q_f32(row);
        const float32x4_t logits1 = vld1q_f32(row + 4);
        const float32x4_t logits2 = vld1q_f32(row + 8);
        const float32x4_t logits3 = vld1q_f32(row + 12);
        const int32x4_t cid = vdupq_n_s32(c);
        const uint32x4_t mask0 = vcgtq_f32(logits0, best0);
        const uint32x4_t mask1 = vcgtq_f32(logits1, best1);
        const uint32x4_t mask2 = vcgtq_f32(logits2, best2);
        const uint32x4_t mask3 = vcgtq_f32(logits3, best3);
        best0 = vbslq_f32(mask0, logits0, best0);
        best1 = vbslq_f32(mask1, logits1, best1);
        best2 = vbslq_f32(mask2, logits2, best2);
        best3 = vbslq_f32(mask3, logits3, best3);
        class0 = vbslq_s32(mask0, cid, class0);
        class1 = vbslq_s32(mask1, cid, class1);
        class2 = vbslq_s32(mask2, cid, class2);
        class3 = vbslq_s32(mask3, cid, class3);
    }
    vst1q_f32(best_logits, best0);
    vst1q_f32(best_logits + 4, best1);
    vst1q_f32(best_logits + 8, best2);
    vst1q_f32(best_logits + 12, best3);
    vst1q_s32(class_ids, class0);
    vst1q_s32(class_ids + 4, class1);
    vst1q_s32(class_ids + 8, class2);
    vst1q_s32(class_ids + 12, class3);
#else
    best_class8_feature_major(mat, anchor_base, class_offset, classes, best_logits, class_ids);
    best_class8_feature_major(mat, anchor_base + 8, class_offset, classes, best_logits + 8, class_ids + 8);
#endif
}

float dfl_value_coordbin_direct(const ncnn::Mat& mat, int anchor, int coord, const DflDecodeConfig& config) {
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
    const size_t base = static_cast<size_t>(coord) * config.regmax * anchors + static_cast<size_t>(anchor);
    float maxv = -std::numeric_limits<float>::infinity();
    for (int b = 0; b < config.regmax; ++b) {
        maxv = std::max(maxv, ptr[base + static_cast<size_t>(b) * anchors]);
    }
    float sum = 0.0f;
    float weighted = 0.0f;
    for (int b = 0; b < config.regmax; ++b) {
        const float e = dfl_exp(ptr[base + static_cast<size_t>(b) * anchors] - maxv);
        sum += e;
        weighted += config.centers[static_cast<size_t>(b)] * e;
    }
    return weighted / std::max(sum, 1e-12f);
}

bool dfl_linear12_direct_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool dfl_centers_are_linear12(const DflDecodeConfig& config, float& start, float& step) {
    if (config.layout != DflLayout::CoordBin || config.regmax != 12 || config.centers.size() != 12) {
        return false;
    }
    start = config.centers[0];
    step = config.centers[1] - config.centers[0];
    for (size_t i = 0; i < config.centers.size(); ++i) {
        const float expected = start + step * static_cast<float>(i);
        if (std::fabs(config.centers[i] - expected) > 1e-5f) {
            return false;
        }
    }
    return true;
}

float dfl_value_coordbin_linear12_direct(const ncnn::Mat& mat, int anchor, int coord, float start, float step) {
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
    const size_t base = static_cast<size_t>(coord) * 12u * static_cast<size_t>(anchors) + static_cast<size_t>(anchor);
    const float v0 = ptr[base + 0u * static_cast<size_t>(anchors)];
    const float v1 = ptr[base + 1u * static_cast<size_t>(anchors)];
    const float v2 = ptr[base + 2u * static_cast<size_t>(anchors)];
    const float v3 = ptr[base + 3u * static_cast<size_t>(anchors)];
    const float v4 = ptr[base + 4u * static_cast<size_t>(anchors)];
    const float v5 = ptr[base + 5u * static_cast<size_t>(anchors)];
    const float v6 = ptr[base + 6u * static_cast<size_t>(anchors)];
    const float v7 = ptr[base + 7u * static_cast<size_t>(anchors)];
    const float v8 = ptr[base + 8u * static_cast<size_t>(anchors)];
    const float v9 = ptr[base + 9u * static_cast<size_t>(anchors)];
    const float v10 = ptr[base + 10u * static_cast<size_t>(anchors)];
    const float v11 = ptr[base + 11u * static_cast<size_t>(anchors)];
    float maxv = v0;
    maxv = std::max(maxv, v1);
    maxv = std::max(maxv, v2);
    maxv = std::max(maxv, v3);
    maxv = std::max(maxv, v4);
    maxv = std::max(maxv, v5);
    maxv = std::max(maxv, v6);
    maxv = std::max(maxv, v7);
    maxv = std::max(maxv, v8);
    maxv = std::max(maxv, v9);
    maxv = std::max(maxv, v10);
    maxv = std::max(maxv, v11);
    const float e0 = dfl_exp(v0 - maxv);
    const float e1 = dfl_exp(v1 - maxv);
    const float e2 = dfl_exp(v2 - maxv);
    const float e3 = dfl_exp(v3 - maxv);
    const float e4 = dfl_exp(v4 - maxv);
    const float e5 = dfl_exp(v5 - maxv);
    const float e6 = dfl_exp(v6 - maxv);
    const float e7 = dfl_exp(v7 - maxv);
    const float e8 = dfl_exp(v8 - maxv);
    const float e9 = dfl_exp(v9 - maxv);
    const float e10 = dfl_exp(v10 - maxv);
    const float e11 = dfl_exp(v11 - maxv);
    const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9 + e10 + e11;
    const float weighted_index =
        e1 + 2.0f * e2 + 3.0f * e3 + 4.0f * e4 + 5.0f * e5 + 6.0f * e6 +
        7.0f * e7 + 8.0f * e8 + 9.0f * e9 + 10.0f * e10 + 11.0f * e11;
    return start + step * (weighted_index / std::max(sum, 1e-12f));
}

void dfl4_value_coordbin_linear12_direct(
    const ncnn::Mat& mat,
    int anchor_base,
    int coord,
    float start,
    float step,
    float out[4]
) {
    if (anchor_base + 4 > mat.w) {
        for (int lane = 0; lane < 4; ++lane) {
            out[lane] = dfl_value_coordbin_linear12_direct(mat, anchor_base + lane, coord, start, step);
        }
        return;
    }
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
    const size_t base = static_cast<size_t>(coord) * 12u * static_cast<size_t>(anchors) + static_cast<size_t>(anchor_base);
#if PHYTIUM_HAS_NEON
    float32x4_t max_v = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    for (int b = 0; b < 12; ++b) {
        const float32x4_t values = vld1q_f32(ptr + base + static_cast<size_t>(b) * anchors);
        max_v = vmaxq_f32(max_v, values);
    }
    if (fast_dfl_exp_enabled()) {
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        float32x4_t weighted_index_v = vdupq_n_f32(0.0f);
        for (int b = 0; b < 12; ++b) {
            const float32x4_t values = vld1q_f32(ptr + base + static_cast<size_t>(b) * anchors);
            const float32x4_t shifted = vsubq_f32(values, max_v);
            const float32x4_t e = dfl_exp4_backend(shifted);
            sum_v = vaddq_f32(sum_v, e);
            weighted_index_v = vmlaq_n_f32(weighted_index_v, e, static_cast<float>(b));
        }
        float32x4_t recip = vrecpeq_f32(sum_v);
        recip = vmulq_f32(vrecpsq_f32(sum_v, recip), recip);
        recip = vmulq_f32(vrecpsq_f32(sum_v, recip), recip);
        const float32x4_t index_v = vmulq_f32(weighted_index_v, recip);
        const float32x4_t out_v = vmlaq_n_f32(vdupq_n_f32(start), index_v, step);
        vst1q_f32(out, out_v);
        return;
    }
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float weighted_index[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < 12; ++b) {
        const float32x4_t values = vld1q_f32(ptr + base + static_cast<size_t>(b) * anchors);
        const float32x4_t shifted = vsubq_f32(values, max_v);
        float tmp[4];
        vst1q_f32(tmp, shifted);
        const float center_index = static_cast<float>(b);
        for (int lane = 0; lane < 4; ++lane) {
            const float e = dfl_exp(tmp[lane]);
            sums[lane] += e;
            weighted_index[lane] += center_index * e;
        }
    }
    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = start + step * (weighted_index[lane] / std::max(sums[lane], 1e-12f));
    }
#else
    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = dfl_value_coordbin_linear12_direct(mat, anchor_base + lane, coord, start, step);
    }
#endif
}

void dfl4_value_coordbin_exact(const ncnn::Mat& mat, int anchor_base, int coord, const DflDecodeConfig& config, float out[4]) {
    if (dfl_linear12_direct_enabled()) {
        float start = 0.0f;
        float step = 0.0f;
        if (dfl_centers_are_linear12(config, start, step)) {
            dfl4_value_coordbin_linear12_direct(mat, anchor_base, coord, start, step, out);
            return;
        }
    }
    if (config.layout != DflLayout::CoordBin || anchor_base + 4 > mat.w) {
        for (int lane = 0; lane < 4; ++lane) {
            const int anchor = anchor_base + lane;
            float maxv = -std::numeric_limits<float>::infinity();
            for (int b = 0; b < config.regmax; ++b) {
                const int feature = config.layout == DflLayout::CoordBin ? coord * config.regmax + b : b * 4 + coord;
                maxv = std::max(maxv, mat_feature(mat, anchor, feature));
            }
            float sum = 0.0f;
            float weighted = 0.0f;
            for (int b = 0; b < config.regmax; ++b) {
                const int feature = config.layout == DflLayout::CoordBin ? coord * config.regmax + b : b * 4 + coord;
                const float e = dfl_exp(mat_feature(mat, anchor, feature) - maxv);
                sum += e;
                weighted += config.centers[static_cast<size_t>(b)] * e;
            }
            out[lane] = weighted / std::max(sum, 1e-12f);
        }
        return;
    }
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
    const size_t base = static_cast<size_t>(coord) * config.regmax * anchors + static_cast<size_t>(anchor_base);
#if PHYTIUM_HAS_NEON
    float32x4_t max_v = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    for (int b = 0; b < config.regmax; ++b) {
        const float32x4_t values = vld1q_f32(ptr + base + static_cast<size_t>(b) * anchors);
        max_v = vmaxq_f32(max_v, values);
    }
    if (fast_dfl_exp_enabled()) {
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        float32x4_t weighted_v = vdupq_n_f32(0.0f);
        for (int b = 0; b < config.regmax; ++b) {
            const float32x4_t values = vld1q_f32(ptr + base + static_cast<size_t>(b) * anchors);
            const float32x4_t shifted = vsubq_f32(values, max_v);
            const float32x4_t e = dfl_exp4_backend(shifted);
            sum_v = vaddq_f32(sum_v, e);
            weighted_v = vmlaq_n_f32(weighted_v, e, config.centers[static_cast<size_t>(b)]);
        }
        float32x4_t recip = vrecpeq_f32(sum_v);
        recip = vmulq_f32(vrecpsq_f32(sum_v, recip), recip);
        recip = vmulq_f32(vrecpsq_f32(sum_v, recip), recip);
        vst1q_f32(out, vmulq_f32(weighted_v, recip));
        return;
    }
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float weighted[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < config.regmax; ++b) {
        const float32x4_t values = vld1q_f32(ptr + base + static_cast<size_t>(b) * anchors);
        const float32x4_t shifted = vsubq_f32(values, max_v);
        float tmp[4];
        vst1q_f32(tmp, shifted);
        const float center = config.centers[static_cast<size_t>(b)];
        for (int lane = 0; lane < 4; ++lane) {
            const float e = dfl_exp(tmp[lane]);
            sums[lane] += e;
            weighted[lane] += center * e;
        }
    }
    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = weighted[lane] / std::max(sums[lane], 1e-12f);
    }
#else
    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = dfl_value_coordbin_direct(mat, anchor_base + lane, coord, config);
    }
#endif
}

void dfl4_value_coordbin_gather(
    const ncnn::Mat& mat,
    const int anchors4[4],
    int coord,
    const DflDecodeConfig& config,
    float out[4]
) {
    if (config.layout != DflLayout::CoordBin) {
        for (int lane = 0; lane < 4; ++lane) {
            const int anchor = anchors4[lane];
            float maxv = -std::numeric_limits<float>::infinity();
            for (int b = 0; b < config.regmax; ++b) {
                const int feature = b * 4 + coord;
                maxv = std::max(maxv, mat_feature(mat, anchor, feature));
            }
            float sum = 0.0f;
            float weighted = 0.0f;
            for (int b = 0; b < config.regmax; ++b) {
                const int feature = b * 4 + coord;
                const float e = dfl_exp(mat_feature(mat, anchor, feature) - maxv);
                sum += e;
                weighted += config.centers[static_cast<size_t>(b)] * e;
            }
            out[lane] = weighted / std::max(sum, 1e-12f);
        }
        return;
    }
    const float* ptr = static_cast<const float*>(mat);
    const int anchors = mat.w;
    const size_t feature_base = static_cast<size_t>(coord) * config.regmax * static_cast<size_t>(anchors);
#if PHYTIUM_HAS_NEON
    float32x4_t max_v = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    for (int b = 0; b < config.regmax; ++b) {
        const float* row = ptr + feature_base + static_cast<size_t>(b) * anchors;
        const float values_raw[4] = {
            row[anchors4[0]],
            row[anchors4[1]],
            row[anchors4[2]],
            row[anchors4[3]],
        };
        const float32x4_t values = vld1q_f32(values_raw);
        max_v = vmaxq_f32(max_v, values);
    }
    float32x4_t sum_v = vdupq_n_f32(0.0f);
    float32x4_t weighted_v = vdupq_n_f32(0.0f);
    for (int b = 0; b < config.regmax; ++b) {
        const float* row = ptr + feature_base + static_cast<size_t>(b) * anchors;
        const float values_raw[4] = {
            row[anchors4[0]],
            row[anchors4[1]],
            row[anchors4[2]],
            row[anchors4[3]],
        };
        const float32x4_t values = vld1q_f32(values_raw);
        const float32x4_t shifted = vsubq_f32(values, max_v);
        const float32x4_t e = dfl_exp4_backend(shifted);
        sum_v = vaddq_f32(sum_v, e);
        weighted_v = vmlaq_n_f32(weighted_v, e, config.centers[static_cast<size_t>(b)]);
    }
    float32x4_t recip = vrecpeq_f32(sum_v);
    recip = vmulq_f32(vrecpsq_f32(sum_v, recip), recip);
    recip = vmulq_f32(vrecpsq_f32(sum_v, recip), recip);
    vst1q_f32(out, vmulq_f32(weighted_v, recip));
#else
    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = dfl_value_coordbin_direct(mat, anchors4[lane], coord, config);
    }
#endif
}

float yolo_value(const ncnn::Mat& out, int anchor, int feature, int anchors, int features, bool feature_major) {
    const float* ptr = static_cast<const float*>(out);
    if (feature_major) {
        return ptr[static_cast<size_t>(feature) * anchors + anchor];
    }
    return ptr[static_cast<size_t>(anchor) * features + feature];
}

Anchor anchor_at(int anchor, int input_size) {
    const int s0 = input_size / 8;
    const int s1 = input_size / 16;
    const int s2 = input_size / 32;
    const int n0 = s0 * s0;
    const int n1 = s1 * s1;
    int side = s0;
    int local = anchor;
    float stride = 8.0f;
    if (anchor >= n0 + n1) {
        side = s2;
        local = anchor - n0 - n1;
        stride = 32.0f;
    } else if (anchor >= n0) {
        side = s1;
        local = anchor - n0;
        stride = 16.0f;
    }
    const int gy = local / side;
    const int gx = local - gy * side;
    return {gx + 0.5f, gy + 0.5f, stride};
}

Anchor level_anchor_at(int anchor, int side, int stride) {
    const int gy = anchor / side;
    const int gx = anchor - gy * side;
    return {gx + 0.5f, gy + 0.5f, static_cast<float>(stride)};
}

float dfl_value(const ncnn::Mat& tail, int anchor, int coord, const DflDecodeConfig& config) {
    if (config.layout == DflLayout::CoordBin) {
        return dfl_value_coordbin_direct(tail, anchor, coord, config);
    }
    float maxv = -std::numeric_limits<float>::infinity();
    for (int b = 0; b < config.regmax; ++b) {
        const int feature = config.layout == DflLayout::CoordBin ? coord * config.regmax + b : b * 4 + coord;
        maxv = std::max(maxv, mat_feature(tail, anchor, feature));
    }
    float sum = 0.0f;
    float weighted = 0.0f;
    for (int b = 0; b < config.regmax; ++b) {
        const int feature = config.layout == DflLayout::CoordBin ? coord * config.regmax + b : b * 4 + coord;
        const float e = dfl_exp(mat_feature(tail, anchor, feature) - maxv);
        sum += e;
        weighted += config.centers[static_cast<size_t>(b)] * e;
    }
    return weighted / std::max(sum, 1e-12f);
}

float dfl_box_value(const ncnn::Mat& box_tail, int anchor, int coord, const DflDecodeConfig& config) {
    if (dfl_linear12_direct_enabled()) {
        float start = 0.0f;
        float step = 0.0f;
        if (dfl_centers_are_linear12(config, start, step)) {
            return dfl_value_coordbin_linear12_direct(box_tail, anchor, coord, start, step);
        }
    }
    if (config.layout == DflLayout::CoordBin) {
        return dfl_value_coordbin_direct(box_tail, anchor, coord, config);
    }
    float maxv = -std::numeric_limits<float>::infinity();
    for (int b = 0; b < config.regmax; ++b) {
        const int feature = config.layout == DflLayout::CoordBin ? coord * config.regmax + b : b * 4 + coord;
        maxv = std::max(maxv, mat_feature(box_tail, anchor, feature));
    }
    float sum = 0.0f;
    float weighted = 0.0f;
    for (int b = 0; b < config.regmax; ++b) {
        const int feature = config.layout == DflLayout::CoordBin ? coord * config.regmax + b : b * 4 + coord;
        const float e = dfl_exp(mat_feature(box_tail, anchor, feature) - maxv);
        sum += e;
        weighted += config.centers[static_cast<size_t>(b)] * e;
    }
    return weighted / std::max(sum, 1e-12f);
}

void decode_box_from_tail(const ncnn::Mat& tail, int anchor, int input_size, const DflDecodeConfig& config, float box[4]) {
    const float l = dfl_value(tail, anchor, 0, config);
    const float t = dfl_value(tail, anchor, 1, config);
    const float r = dfl_value(tail, anchor, 2, config);
    const float b = dfl_value(tail, anchor, 3, config);
    const Anchor a = anchor_at(anchor, input_size);
    box[0] = (a.x + (r - l) * 0.5f) * a.stride;
    box[1] = (a.y + (b - t) * 0.5f) * a.stride;
    box[2] = (l + r) * a.stride;
    box[3] = (t + b) * a.stride;
}

void decode_box_from_tail4(const ncnn::Mat& tail, int anchor_base, int input_size, const DflDecodeConfig& config, float boxes[4][4]) {
    float l[4], t[4], r[4], b[4];
    dfl4_value_coordbin_exact(tail, anchor_base, 0, config, l);
    dfl4_value_coordbin_exact(tail, anchor_base, 1, config, t);
    dfl4_value_coordbin_exact(tail, anchor_base, 2, config, r);
    dfl4_value_coordbin_exact(tail, anchor_base, 3, config, b);
    for (int lane = 0; lane < 4; ++lane) {
        const Anchor a = anchor_at(anchor_base + lane, input_size);
        boxes[lane][0] = (a.x + (r[lane] - l[lane]) * 0.5f) * a.stride;
        boxes[lane][1] = (a.y + (b[lane] - t[lane]) * 0.5f) * a.stride;
        boxes[lane][2] = (l[lane] + r[lane]) * a.stride;
        boxes[lane][3] = (t[lane] + b[lane]) * a.stride;
    }
}

void decode_box_from_tail_gather4(
    const ncnn::Mat& tail,
    const int anchors4[4],
    int input_size,
    const DflDecodeConfig& config,
    float boxes[4][4]
) {
    float l[4], t[4], r[4], b[4];
    dfl4_value_coordbin_gather(tail, anchors4, 0, config, l);
    dfl4_value_coordbin_gather(tail, anchors4, 1, config, t);
    dfl4_value_coordbin_gather(tail, anchors4, 2, config, r);
    dfl4_value_coordbin_gather(tail, anchors4, 3, config, b);
    for (int lane = 0; lane < 4; ++lane) {
        const Anchor a = anchor_at(anchors4[lane], input_size);
        boxes[lane][0] = (a.x + (r[lane] - l[lane]) * 0.5f) * a.stride;
        boxes[lane][1] = (a.y + (b[lane] - t[lane]) * 0.5f) * a.stride;
        boxes[lane][2] = (l[lane] + r[lane]) * a.stride;
        boxes[lane][3] = (t[lane] + b[lane]) * a.stride;
    }
}

void decode_box_from_level_tail(
    const ncnn::Mat& box_tail,
    int anchor,
    int side,
    int stride,
    const DflDecodeConfig& config,
    float box[4]
) {
    const float l = dfl_box_value(box_tail, anchor, 0, config);
    const float t = dfl_box_value(box_tail, anchor, 1, config);
    const float r = dfl_box_value(box_tail, anchor, 2, config);
    const float b = dfl_box_value(box_tail, anchor, 3, config);
    const Anchor a = level_anchor_at(anchor, side, stride);
    box[0] = (a.x + (r - l) * 0.5f) * a.stride;
    box[1] = (a.y + (b - t) * 0.5f) * a.stride;
    box[2] = (l + r) * a.stride;
    box[3] = (t + b) * a.stride;
}

void decode_box_from_level_tail4(
    const ncnn::Mat& box_tail,
    int anchor_base,
    int side,
    int stride,
    const DflDecodeConfig& config,
    float boxes[4][4]
) {
    float l[4], t[4], r[4], b[4];
    dfl4_value_coordbin_exact(box_tail, anchor_base, 0, config, l);
    dfl4_value_coordbin_exact(box_tail, anchor_base, 1, config, t);
    dfl4_value_coordbin_exact(box_tail, anchor_base, 2, config, r);
    dfl4_value_coordbin_exact(box_tail, anchor_base, 3, config, b);
    for (int lane = 0; lane < 4; ++lane) {
        const Anchor a = level_anchor_at(anchor_base + lane, side, stride);
        boxes[lane][0] = (a.x + (r[lane] - l[lane]) * 0.5f) * a.stride;
        boxes[lane][1] = (a.y + (b[lane] - t[lane]) * 0.5f) * a.stride;
        boxes[lane][2] = (l[lane] + r[lane]) * a.stride;
        boxes[lane][3] = (t[lane] + b[lane]) * a.stride;
    }
}

void decode_box_from_level_tail_gather4(
    const ncnn::Mat& box_tail,
    const int anchors4[4],
    int side,
    int stride,
    const DflDecodeConfig& config,
    float boxes[4][4]
) {
    float l[4], t[4], r[4], b[4];
    dfl4_value_coordbin_gather(box_tail, anchors4, 0, config, l);
    dfl4_value_coordbin_gather(box_tail, anchors4, 1, config, t);
    dfl4_value_coordbin_gather(box_tail, anchors4, 2, config, r);
    dfl4_value_coordbin_gather(box_tail, anchors4, 3, config, b);
    for (int lane = 0; lane < 4; ++lane) {
        const Anchor a = level_anchor_at(anchors4[lane], side, stride);
        boxes[lane][0] = (a.x + (r[lane] - l[lane]) * 0.5f) * a.stride;
        boxes[lane][1] = (a.y + (b[lane] - t[lane]) * 0.5f) * a.stride;
        boxes[lane][2] = (l[lane] + r[lane]) * a.stride;
        boxes[lane][3] = (t[lane] + b[lane]) * a.stride;
    }
}

Detection scale_detection(float cx, float cy, float bw, float bh, float score, int class_id, const TensorMeta& meta) {
    Detection det;
    det.x1 = clampf((cx - bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
    det.y1 = clampf((cy - bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
    det.x2 = clampf((cx + bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
    det.y2 = clampf((cy + bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
    det.score = score;
    det.class_id = class_id;
    return det;
}

std::vector<float> parse_dfl_centers(const std::string& value) {
    std::string normalized = value;
    for (char& ch : normalized) {
        if (ch == ',') {
            ch = ' ';
        }
    }
    std::istringstream in(normalized);
    std::vector<float> centers;
    float v = 0.0f;
    while (in >> v) {
        centers.push_back(v);
    }
    if (in.fail() && !in.eof()) {
        throw std::runtime_error("invalid --dfl-centers value: " + value);
    }
    return centers;
}

} // namespace

OutputProfile parse_output_profile(const std::string& value) {
    if (value.empty() || value == "out0" || value == "out0_baseline" || value == "baseline") {
        return OutputProfile::Out0Baseline;
    }
    if (value == "tail301" || value == "tail301_fast" || value == "fast_301") {
        return OutputProfile::Tail301Fast;
    }
    if (value == "perlevel_tail" || value == "perlevel_tail_fast" || value == "multi_tail" || value == "multi_level_tail") {
        return OutputProfile::PerLevelTailFast;
    }
    throw std::runtime_error("unsupported output profile: " + value);
}

const char* output_profile_name(OutputProfile profile) {
    if (profile == OutputProfile::Tail301Fast) {
        return "tail301_fast";
    }
    if (profile == OutputProfile::PerLevelTailFast) {
        return "perlevel_tail_fast";
    }
    return "out0_baseline";
}

const char* output_blob_for_profile(OutputProfile profile, const char* fallback) {
    if (fallback && std::strlen(fallback) > 0) {
        return fallback;
    }
    if (profile == OutputProfile::Tail301Fast) {
        return "301";
    }
    return "out0";
}

DflLayout parse_dfl_layout(const std::string& value) {
    if (value.empty() || value == "coord_bin") {
        return DflLayout::CoordBin;
    }
    if (value == "bin_coord") {
        return DflLayout::BinCoord;
    }
    throw std::runtime_error("unsupported DFL layout: " + value);
}

const char* dfl_layout_name(DflLayout layout) {
    return layout == DflLayout::BinCoord ? "bin_coord" : "coord_bin";
}

DflDecodeConfig make_dfl_decode_config(DflLayout layout, int regmax, float rp_range, const std::string& centers) {
    if (regmax < 0) {
        throw std::runtime_error("--dfl-regmax must be >= 0");
    }
    if (rp_range < 0.0f) {
        throw std::runtime_error("--dfl-rp-range must be >= 0");
    }
    DflDecodeConfig config;
    config.layout = layout;
    config.regmax = regmax;
    config.rp_range = rp_range;
    config.centers = parse_dfl_centers(centers);
    if (!config.centers.empty()) {
        if (config.regmax == 0) {
            config.regmax = static_cast<int>(config.centers.size());
        } else if (static_cast<int>(config.centers.size()) != config.regmax) {
            throw std::runtime_error("--dfl-centers length must match --dfl-regmax");
        }
    }
    return config;
}

DflDecodeConfig resolve_dfl_decode_config(const DflDecodeConfig& config, int tail_features) {
    DflDecodeConfig resolved = config;
    int inferred_regmax = 0;
    if (tail_features > 0) {
        if (tail_features <= 80 || (tail_features - 80) % 4 != 0) {
            throw std::runtime_error("tail301 feature count must be 4 * regmax + 80");
        }
        inferred_regmax = (tail_features - 80) / 4;
    }
    if (resolved.regmax <= 0) {
        resolved.regmax = inferred_regmax > 0 ? inferred_regmax : 16;
    }
    if (inferred_regmax > 0 && resolved.regmax != inferred_regmax) {
        std::ostringstream msg;
        msg << "tail301 DFL regmax mismatch: requested " << resolved.regmax
            << ", inferred " << inferred_regmax << " from feature count " << tail_features;
        throw std::runtime_error(msg.str());
    }
    if (!resolved.centers.empty() && static_cast<int>(resolved.centers.size()) != resolved.regmax) {
        throw std::runtime_error("DFL center count must match effective regmax");
    }
    if (resolved.centers.empty()) {
        resolved.centers.reserve(static_cast<size_t>(resolved.regmax));
        if (resolved.rp_range > 0.0f && resolved.regmax > 1) {
            for (int i = 0; i < resolved.regmax; ++i) {
                resolved.centers.push_back(resolved.rp_range * static_cast<float>(i) / static_cast<float>(resolved.regmax - 1));
            }
        } else {
            for (int i = 0; i < resolved.regmax; ++i) {
                resolved.centers.push_back(static_cast<float>(i));
            }
        }
    }
    return resolved;
}

std::string dfl_centers_json(const DflDecodeConfig& config) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < config.centers.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << config.centers[i];
    }
    out << "]";
    return out.str();
}

std::vector<Detection> decode_out0(const ncnn::Mat& out, const TensorMeta& meta, float conf_thr) {
    int anchors = 0;
    int features = 0;
    bool feature_major = true;

    if (out.dims == 2 || (out.dims == 3 && out.c == 1)) {
        if (out.h >= 5 && out.w >= out.h) {
            anchors = out.w;
            features = out.h;
            feature_major = true;
        } else if (out.w >= 5 && out.h > out.w) {
            anchors = out.h;
            features = out.w;
            feature_major = false;
        }
    }
    if (anchors <= 0 || features < 5) {
        throw std::runtime_error("unsupported YOLO out0 shape");
    }

    const int classes = features - 4;
    std::vector<Detection> detections;
    detections.reserve(512);
    for (int a = 0; a < anchors; ++a) {
        int class_id = 0;
        float best = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < classes; ++c) {
            const float score = yolo_value(out, a, 4 + c, anchors, features, feature_major);
            if (score > best) {
                best = score;
                class_id = c;
            }
        }
        if (best < conf_thr) {
            continue;
        }
        detections.push_back(scale_detection(
            yolo_value(out, a, 0, anchors, features, feature_major),
            yolo_value(out, a, 1, anchors, features, feature_major),
            yolo_value(out, a, 2, anchors, features, feature_major),
            yolo_value(out, a, 3, anchors, features, feature_major),
            best,
            class_id,
            meta
        ));
    }
    return detections;
}

std::vector<Detection> decode_tail301(
    const ncnn::Mat& tail,
    const TensorMeta& meta,
    int input_size,
    const DflDecodeConfig& config,
    float conf_thr
) {
    if (tail.dims != 2) {
        throw std::runtime_error("tail301 blob must be a 2D tensor");
    }
    const DflDecodeConfig resolved = resolve_dfl_decode_config(config, tail.h);
    const int class_offset = 4 * resolved.regmax;
    const int expected_features = class_offset + 80;
    if (tail.h != expected_features) {
        std::ostringstream msg;
        msg << "tail301 blob feature count mismatch: got " << tail.h << ", expected " << expected_features;
        throw std::runtime_error(msg.str());
    }
    const int anchors = tail.w;
    const float logit_thr = std::log(conf_thr / std::max(1.0f - conf_thr, 1e-6f));
    std::vector<Detection> detections;
    detections.reserve(512);
    if (candidate_compact_dfl_enabled()) {
        std::vector<DecodeCandidate> candidates;
        const int streaming_topk = streaming_pre_dfl_topk_enabled() ? pre_dfl_topk_limit() : 0;
        candidates.reserve(streaming_topk > 0 ? static_cast<size_t>(streaming_topk) : 512);
        int scan = 0;
        if (anchor_block16_enabled()) {
            for (; scan + 16 <= anchors; scan += 16) {
                float best_logits[16];
                int class_ids[16];
                best_class16_feature_major(tail, scan, class_offset, 80, best_logits, class_ids);
                for (int lane = 0; lane < 16; ++lane) {
                    if (best_logits[lane] >= logit_thr) {
                        append_decode_candidate(candidates, {scan + lane, best_logits[lane], class_ids[lane]}, streaming_topk);
                    }
                }
            }
        }
        if (anchor_block8_enabled()) {
            for (; scan + 8 <= anchors; scan += 8) {
                float best_logits[8];
                int class_ids[8];
                best_class8_feature_major(tail, scan, class_offset, 80, best_logits, class_ids);
                for (int lane = 0; lane < 8; ++lane) {
                    if (best_logits[lane] >= logit_thr) {
                        append_decode_candidate(candidates, {scan + lane, best_logits[lane], class_ids[lane]}, streaming_topk);
                    }
                }
            }
        }
        if (anchor_block4_enabled()) {
            for (; scan + 4 <= anchors; scan += 4) {
                float best_logits[4];
                int class_ids[4];
                best_class4_feature_major(tail, scan, class_offset, 80, best_logits, class_ids);
                for (int lane = 0; lane < 4; ++lane) {
                    if (best_logits[lane] >= logit_thr) {
                        append_decode_candidate(candidates, {scan + lane, best_logits[lane], class_ids[lane]}, streaming_topk);
                    }
                }
            }
        }
        for (; scan < anchors; ++scan) {
            int class_id = 0;
            float best_logit = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < 80; ++c) {
                const float logit = mat_feature(tail, scan, class_offset + c);
                if (logit > best_logit) {
                    best_logit = logit;
                    class_id = c;
                }
            }
            if (best_logit >= logit_thr) {
                append_decode_candidate(candidates, {scan, best_logit, class_id}, streaming_topk);
            }
        }
        if (streaming_topk > 0) {
            std::sort(candidates.begin(), candidates.end(), candidate_higher_score);
        } else {
            prune_pre_dfl_topk(candidates);
        }
        size_t candidate_index = 0;
        if (candidate_batch_dfl_enabled() && resolved.layout == DflLayout::CoordBin) {
            for (; candidate_index + 4 <= candidates.size(); candidate_index += 4) {
                int anchors4[4];
                float logits4[4];
                int class_ids4[4];
                for (int lane = 0; lane < 4; ++lane) {
                    const DecodeCandidate& candidate = candidates[candidate_index + static_cast<size_t>(lane)];
                    anchors4[lane] = candidate.anchor;
                    logits4[lane] = candidate.best_logit;
                    class_ids4[lane] = candidate.class_id;
                }
                float boxes4[4][4];
                decode_box_from_tail_gather4(tail, anchors4, input_size, resolved, boxes4);
                float scores4[4];
                if (fast_score_sigmoid_enabled()) {
                    score_sigmoid4(logits4, scores4);
                } else {
                    for (int lane = 0; lane < 4; ++lane) {
                        scores4[lane] = score_sigmoid(logits4[lane]);
                    }
                }
                for (int lane = 0; lane < 4; ++lane) {
                    detections.push_back(scale_detection(
                        boxes4[lane][0],
                        boxes4[lane][1],
                        boxes4[lane][2],
                        boxes4[lane][3],
                        scores4[lane],
                        class_ids4[lane],
                        meta
                    ));
                }
            }
        }
        for (; candidate_index < candidates.size(); ++candidate_index) {
            const DecodeCandidate& candidate = candidates[candidate_index];
            float box[4];
            decode_box_from_tail(tail, candidate.anchor, input_size, resolved, box);
            detections.push_back(scale_detection(
                box[0],
                box[1],
                box[2],
                box[3],
                score_sigmoid(candidate.best_logit),
                candidate.class_id,
                meta
            ));
        }
        return detections;
    }
    int a = 0;
    if (anchor_block16_enabled()) {
        for (; a + 16 <= anchors; a += 16) {
            float best_logits[16];
            int class_ids[16];
            best_class16_feature_major(tail, a, class_offset, 80, best_logits, class_ids);
            for (int lane = 0; lane < 16; ++lane) {
                if (best_logits[lane] < logit_thr) {
                    continue;
                }
                float box[4];
                decode_box_from_tail(tail, a + lane, input_size, resolved, box);
                detections.push_back(scale_detection(
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    score_sigmoid(best_logits[lane]),
                    class_ids[lane],
                    meta
                ));
            }
        }
    }
    if (anchor_block8_enabled()) {
        for (; a + 8 <= anchors; a += 8) {
            float best_logits[8];
            int class_ids[8];
            best_class8_feature_major(tail, a, class_offset, 80, best_logits, class_ids);
            bool pass[8];
            int pass_count = 0;
            for (int lane = 0; lane < 8; ++lane) {
                pass[lane] = best_logits[lane] >= logit_thr;
                pass_count += pass[lane] ? 1 : 0;
            }
            float scores8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const bool use_fast_score8 = fast_score_sigmoid_enabled() && pass_count > 0;
            if (use_fast_score8) {
                score_sigmoid4(best_logits, scores8);
                score_sigmoid4(best_logits + 4, scores8 + 4);
            }
            for (int lane = 0; lane < 8; ++lane) {
                if (!pass[lane]) {
                    continue;
                }
                float box[4];
                decode_box_from_tail(tail, a + lane, input_size, resolved, box);
                detections.push_back(scale_detection(
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    use_fast_score8 ? scores8[lane] : score_sigmoid(best_logits[lane]),
                    class_ids[lane],
                    meta
                ));
            }
        }
    }
    if (anchor_block4_enabled()) {
        for (; a + 4 <= anchors; a += 4) {
        float best_logits[4];
        int class_ids[4];
        best_class4_feature_major(tail, a, class_offset, 80, best_logits, class_ids);
        bool pass[4];
        int pass_count = 0;
        for (int lane = 0; lane < 4; ++lane) {
            pass[lane] = best_logits[lane] >= logit_thr;
            pass_count += pass[lane] ? 1 : 0;
        }
        float scores4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool use_fast_score4 = fast_score_sigmoid_enabled() && pass_count > 0;
        if (use_fast_score4) {
            score_sigmoid4(best_logits, scores4);
        }
        float boxes4[4][4];
        const bool use_dfl4 =
            pass_count >= anchor_block4_dfl_min_pass() &&
            anchor_block4_dfl_enabled() &&
            resolved.layout == DflLayout::CoordBin;
        if (use_dfl4) {
            decode_box_from_tail4(tail, a, input_size, resolved, boxes4);
        }
        for (int lane = 0; lane < 4; ++lane) {
            if (!pass[lane]) {
                continue;
            }
            float box[4];
            if (use_dfl4) {
                std::copy(boxes4[lane], boxes4[lane] + 4, box);
            } else {
                decode_box_from_tail(tail, a + lane, input_size, resolved, box);
            }
            detections.push_back(scale_detection(
                box[0],
                box[1],
                    box[2],
                    box[3],
                    use_fast_score4 ? scores4[lane] : score_sigmoid(best_logits[lane]),
                    class_ids[lane],
                    meta
                ));
            }
        }
    }
    for (; a < anchors; ++a) {
        int class_id = 0;
        float best_logit = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < 80; ++c) {
            const float logit = mat_feature(tail, a, class_offset + c);
            if (logit > best_logit) {
                best_logit = logit;
                class_id = c;
            }
        }
        if (best_logit < logit_thr) {
            continue;
        }
        float box[4];
        decode_box_from_tail(tail, a, input_size, resolved, box);
        detections.push_back(scale_detection(box[0], box[1], box[2], box[3], score_sigmoid(best_logit), class_id, meta));
    }
    return detections;
}

std::vector<Detection> decode_tail301(
    const ncnn::Mat& tail,
    const TensorMeta& meta,
    int input_size,
    DflLayout layout,
    float conf_thr
) {
    return decode_tail301(tail, meta, input_size, make_dfl_decode_config(layout, 0, 0.0f, ""), conf_thr);
}

std::vector<Detection> decode_perlevel_tail(
    const std::vector<ncnn::Mat>& box_tails,
    const std::vector<ncnn::Mat>& cls_logits,
    const TensorMeta& meta,
    const std::vector<int>& strides,
    const DflDecodeConfig& config,
    float conf_thr
) {
    return decode_perlevel_tail(
        box_tails,
        cls_logits,
        meta,
        strides,
        std::vector<DflDecodeConfig>(box_tails.size(), config),
        conf_thr
    );
}

std::vector<Detection> decode_perlevel_tail(
    const std::vector<ncnn::Mat>& box_tails,
    const std::vector<ncnn::Mat>& cls_logits,
    const TensorMeta& meta,
    const std::vector<int>& strides,
    const std::vector<DflDecodeConfig>& configs,
    float conf_thr
) {
    if (box_tails.size() != cls_logits.size() || box_tails.size() != strides.size() || box_tails.size() != configs.size()) {
        throw std::runtime_error("per-level tail requires the same number of box, cls, stride, and config entries");
    }
    const float logit_thr = std::log(conf_thr / std::max(1.0f - conf_thr, 1e-6f));
    std::vector<Detection> detections;
    detections.reserve(512);
    for (size_t level = 0; level < box_tails.size(); ++level) {
        const ncnn::Mat& box_tail = box_tails[level];
        const ncnn::Mat& cls_tail = cls_logits[level];
        const int box_features = flattened_feature_count(box_tail);
        if ((box_tail.dims != 2 && box_tail.dims != 3) || cls_tail.dims != 2) {
            throw std::runtime_error("per-level box blob must be 2D/3D and cls blob must be 2D");
        }
        // NCNN exports both Reshape-only DFL blobs (`coord_bin`, w=anchors,h=regmax,c=4)
        // and Reshape->Permute blobs (`bin_coord`, w=anchors,h=4,c=regmax).  Both
        // are valid for the native decoder; the former avoids the runtime Permute
        // and is useful for export-layout co-design experiments.
        if (box_tail.w != cls_tail.w || cls_tail.h < 1 || box_features <= 0 || box_features % 4 != 0) {
            throw std::runtime_error("per-level box/cls blob shape mismatch");
        }
        const DflDecodeConfig resolved = resolve_dfl_decode_config(configs[level], box_features + 80);
        const int stride = strides[level];
        const int side = static_cast<int>(std::round(std::sqrt(static_cast<float>(box_tail.w))));
        if (side <= 0 || side * side != box_tail.w) {
            throw std::runtime_error("per-level anchor count is not a square grid");
        }
        if (candidate_compact_dfl_enabled()) {
            std::vector<DecodeCandidate> candidates;
            const int streaming_topk = streaming_pre_dfl_topk_enabled() ? pre_dfl_topk_limit() : 0;
            candidates.reserve(streaming_topk > 0 ? static_cast<size_t>(streaming_topk) : 256);
            int scan = 0;
            if (anchor_block16_enabled()) {
                for (; scan + 16 <= box_tail.w; scan += 16) {
                    float best_logits[16];
                    int class_ids[16];
                    best_class16_feature_major(cls_tail, scan, 0, cls_tail.h, best_logits, class_ids);
                    for (int lane = 0; lane < 16; ++lane) {
                        if (best_logits[lane] >= logit_thr) {
                            append_decode_candidate(candidates, {scan + lane, best_logits[lane], class_ids[lane]}, streaming_topk);
                        }
                    }
                }
            }
            if (anchor_block8_enabled()) {
                for (; scan + 8 <= box_tail.w; scan += 8) {
                    float best_logits[8];
                    int class_ids[8];
                    best_class8_feature_major(cls_tail, scan, 0, cls_tail.h, best_logits, class_ids);
                    for (int lane = 0; lane < 8; ++lane) {
                        if (best_logits[lane] >= logit_thr) {
                            append_decode_candidate(candidates, {scan + lane, best_logits[lane], class_ids[lane]}, streaming_topk);
                        }
                    }
                }
            }
            if (anchor_block4_enabled()) {
                for (; scan + 4 <= box_tail.w; scan += 4) {
                    float best_logits[4];
                    int class_ids[4];
                    best_class4_feature_major(cls_tail, scan, 0, cls_tail.h, best_logits, class_ids);
                    for (int lane = 0; lane < 4; ++lane) {
                        if (best_logits[lane] >= logit_thr) {
                            append_decode_candidate(candidates, {scan + lane, best_logits[lane], class_ids[lane]}, streaming_topk);
                        }
                    }
                }
            }
            for (; scan < box_tail.w; ++scan) {
                int class_id = 0;
                float best_logit = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < cls_tail.h; ++c) {
                    const float logit = mat_feature(cls_tail, scan, c);
                    if (logit > best_logit) {
                        best_logit = logit;
                        class_id = c;
                    }
                }
                if (best_logit >= logit_thr) {
                    append_decode_candidate(candidates, {scan, best_logit, class_id}, streaming_topk);
                }
            }
        if (streaming_topk > 0) {
            std::sort(candidates.begin(), candidates.end(), candidate_higher_score);
        } else {
            prune_pre_dfl_topk(candidates);
        }
            size_t candidate_index = 0;
            if (candidate_batch_dfl_enabled() && resolved.layout == DflLayout::CoordBin) {
                for (; candidate_index + 4 <= candidates.size(); candidate_index += 4) {
                    int anchors4[4];
                    float logits4[4];
                    int class_ids4[4];
                    for (int lane = 0; lane < 4; ++lane) {
                        const DecodeCandidate& candidate = candidates[candidate_index + static_cast<size_t>(lane)];
                        anchors4[lane] = candidate.anchor;
                        logits4[lane] = candidate.best_logit;
                        class_ids4[lane] = candidate.class_id;
                    }
                    float boxes4[4][4];
                    decode_box_from_level_tail_gather4(box_tail, anchors4, side, stride, resolved, boxes4);
                    float scores4[4];
                    if (fast_score_sigmoid_enabled()) {
                        score_sigmoid4(logits4, scores4);
                    } else {
                        for (int lane = 0; lane < 4; ++lane) {
                            scores4[lane] = score_sigmoid(logits4[lane]);
                        }
                    }
                    for (int lane = 0; lane < 4; ++lane) {
                        detections.push_back(scale_detection(
                            boxes4[lane][0],
                            boxes4[lane][1],
                            boxes4[lane][2],
                            boxes4[lane][3],
                            scores4[lane],
                            class_ids4[lane],
                            meta
                        ));
                    }
                }
            }
            for (; candidate_index < candidates.size(); ++candidate_index) {
                const DecodeCandidate& candidate = candidates[candidate_index];
                float box[4];
                decode_box_from_level_tail(box_tail, candidate.anchor, side, stride, resolved, box);
                detections.push_back(scale_detection(
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    score_sigmoid(candidate.best_logit),
                    candidate.class_id,
                    meta
                ));
            }
            continue;
        }
        int a = 0;
        if (anchor_block16_enabled()) {
            for (; a + 16 <= box_tail.w; a += 16) {
                float best_logits[16];
                int class_ids[16];
                best_class16_feature_major(cls_tail, a, 0, cls_tail.h, best_logits, class_ids);
                for (int lane = 0; lane < 16; ++lane) {
                    if (best_logits[lane] < logit_thr) {
                        continue;
                    }
                    float box[4];
                    decode_box_from_level_tail(box_tail, a + lane, side, stride, resolved, box);
                    detections.push_back(scale_detection(
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        score_sigmoid(best_logits[lane]),
                        class_ids[lane],
                        meta
                    ));
                }
            }
        }
        if (anchor_block8_enabled()) {
            for (; a + 8 <= box_tail.w; a += 8) {
                float best_logits[8];
                int class_ids[8];
                best_class8_feature_major(cls_tail, a, 0, cls_tail.h, best_logits, class_ids);
                bool pass[8];
                int pass_count = 0;
                for (int lane = 0; lane < 8; ++lane) {
                    pass[lane] = best_logits[lane] >= logit_thr;
                    pass_count += pass[lane] ? 1 : 0;
                }
                float scores8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const bool use_fast_score8 = fast_score_sigmoid_enabled() && pass_count > 0;
                if (use_fast_score8) {
                    score_sigmoid4(best_logits, scores8);
                    score_sigmoid4(best_logits + 4, scores8 + 4);
                }
                for (int lane = 0; lane < 8; ++lane) {
                    if (!pass[lane]) {
                        continue;
                    }
                    float box[4];
                    decode_box_from_level_tail(box_tail, a + lane, side, stride, resolved, box);
                    detections.push_back(scale_detection(
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        use_fast_score8 ? scores8[lane] : score_sigmoid(best_logits[lane]),
                        class_ids[lane],
                        meta
                    ));
                }
            }
        }
        if (anchor_block4_enabled()) {
            for (; a + 4 <= box_tail.w; a += 4) {
            float best_logits[4];
            int class_ids[4];
            best_class4_feature_major(cls_tail, a, 0, cls_tail.h, best_logits, class_ids);
            bool pass[4];
            int pass_count = 0;
            for (int lane = 0; lane < 4; ++lane) {
                pass[lane] = best_logits[lane] >= logit_thr;
                pass_count += pass[lane] ? 1 : 0;
            }
            float scores4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool use_fast_score4 = fast_score_sigmoid_enabled() && pass_count > 0;
            if (use_fast_score4) {
                score_sigmoid4(best_logits, scores4);
            }
            float boxes4[4][4];
            const bool use_dfl4 =
                pass_count >= anchor_block4_dfl_min_pass() &&
                anchor_block4_dfl_enabled() &&
                resolved.layout == DflLayout::CoordBin;
            if (use_dfl4) {
                decode_box_from_level_tail4(box_tail, a, side, stride, resolved, boxes4);
            }
            for (int lane = 0; lane < 4; ++lane) {
                if (!pass[lane]) {
                    continue;
                }
                float box[4];
                if (use_dfl4) {
                    std::copy(boxes4[lane], boxes4[lane] + 4, box);
                } else {
                    decode_box_from_level_tail(box_tail, a + lane, side, stride, resolved, box);
                }
                detections.push_back(scale_detection(
                    box[0],
                    box[1],
                        box[2],
                        box[3],
                        use_fast_score4 ? scores4[lane] : score_sigmoid(best_logits[lane]),
                        class_ids[lane],
                        meta
                    ));
                }
            }
        }
        for (; a < box_tail.w; ++a) {
            int class_id = 0;
            float best_logit = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < cls_tail.h; ++c) {
                const float logit = mat_feature(cls_tail, a, c);
                if (logit > best_logit) {
                    best_logit = logit;
                    class_id = c;
                }
            }
            if (best_logit < logit_thr) {
                continue;
            }
            float box[4];
            decode_box_from_level_tail(box_tail, a, side, stride, resolved, box);
            detections.push_back(scale_detection(box[0], box[1], box[2], box[3], score_sigmoid(best_logit), class_id, meta));
        }
    }
    return detections;
}

float box_iou(const Detection& a, const Detection& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-7f);
}

std::vector<int> nms_indices(const std::vector<Detection>& detections, float iou_thr, int max_keep) {
    std::vector<int> order(detections.size());
    for (size_t i = 0; i < detections.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return detections[static_cast<size_t>(a)].score > detections[static_cast<size_t>(b)].score;
    });

    std::vector<unsigned char> suppressed(detections.size(), 0);
    std::vector<int> keep;
    keep.reserve(max_keep > 0 ? static_cast<size_t>(max_keep) : detections.size());
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int i = order[oi];
        if (suppressed[static_cast<size_t>(i)]) {
            continue;
        }
        keep.push_back(i);
        if (max_keep > 0 && static_cast<int>(keep.size()) >= max_keep) {
            break;
        }
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const int j = order[oj];
            if (!suppressed[static_cast<size_t>(j)] &&
                box_iou(detections[static_cast<size_t>(i)], detections[static_cast<size_t>(j)]) > iou_thr) {
                suppressed[static_cast<size_t>(j)] = 1;
            }
        }
    }
    return keep;
}

std::vector<Detection> nms_detections(const std::vector<Detection>& detections, float iou_thr, int max_keep) {
    std::vector<int> keep = nms_indices(detections, iou_thr, max_keep);
    std::vector<Detection> out;
    out.reserve(keep.size());
    for (int idx : keep) {
        out.push_back(detections[static_cast<size_t>(idx)]);
    }
    return out;
}

} // namespace phytium

