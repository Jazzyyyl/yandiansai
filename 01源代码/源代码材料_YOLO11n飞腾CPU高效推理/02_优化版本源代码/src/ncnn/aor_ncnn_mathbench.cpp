#include "phytium_fast_math.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if PHYTIUM_FASTMATH_HAS_NEON
#include "platform.h"
#include "layer/arm/neon_mathfun.h"
#endif

#if PHYTIUM_FASTMATH_HAS_AORLIB
#define PHYTIUM_AOR_OFFICIAL_AVAILABLE 1
#else
#define PHYTIUM_AOR_OFFICIAL_AVAILABLE 0
#endif

namespace {

using Clock = std::chrono::steady_clock;
using BatchFn = void (*)(const float*, float*, int);

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
};

struct ErrorStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rms_abs = 0.0;
};

struct BenchRow {
    std::string name;
    std::string family;
    std::string baseline;
    bool available = true;
    Stats stats;
    ErrorStats err;
};

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end == value || parsed <= 0) return fallback;
    return static_cast<int>(parsed);
}

std::string json_escape(const std::string& text) {
    std::ostringstream out;
    for (char ch : text) {
        switch (ch) {
        case '\\': out << "\\\\"; break;
        case '"': out << "\\\""; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default: out << ch; break;
        }
    }
    return out.str();
}

Stats summarize(std::vector<double> values) {
    Stats stats;
    if (values.empty()) return stats;
    std::sort(values.begin(), values.end());
    stats.mean_ms = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    stats.p50_ms = values[values.size() / 2];
    stats.p95_ms = values[std::min(values.size() - 1, static_cast<size_t>(values.size() * 95 / 100))];
    return stats;
}

template <typename Fn>
Stats bench(Fn&& fn, int warmup, int runs) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return summarize(std::move(values));
}

ErrorStats error_stats(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrorStats err;
    if (ref.empty() || ref.size() != got.size()) return err;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        const double abs_err = std::fabs(diff);
        err.max_abs = std::max(err.max_abs, abs_err);
        sum += abs_err;
        sum_sq += diff * diff;
    }
    err.mean_abs = sum / ref.size();
    err.rms_abs = std::sqrt(sum_sq / ref.size());
    return err;
}

void scalar_exp(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = std::exp(src[i]);
}

void scalar_sigmoid(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
}

void scalar_swish(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}

void inline_aor_exp_neg(const float* src, float* dst, int n) {
    phytium::fastmath::exp_batch_aor(src, dst, n);
}

void inline_aor_sigmoid(const float* src, float* dst, int n) {
    phytium::fastmath::sigmoid_batch_aor(src, dst, n);
}

void inline_aor_swish(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(src + i);
        const float32x4_t sig = phytium::fastmath::sigmoid_aor4(x);
        vst1q_f32(dst + i, vmulq_f32(x, sig));
    }
#endif
    for (; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}

void ncnn_exp_batch(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, exp_ps(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = std::exp(src[i]);
}

void ncnn_sigmoid_batch(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, sigmoid_ps(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
}

void ncnn_swish_batch(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_FASTMATH_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(src + i);
        vst1q_f32(dst + i, vmulq_f32(x, sigmoid_ps(x)));
    }
#endif
    for (; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}

void official_aor_exp(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_AOR_OFFICIAL_AVAILABLE
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, _ZGVnN4v_expf(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = std::exp(src[i]);
}

void official_aor_exp_1u(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_AOR_OFFICIAL_AVAILABLE
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, _ZGVnN4v_expf_1u(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = std::exp(src[i]);
}

void official_aor_sigmoid(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_AOR_OFFICIAL_AVAILABLE
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(src + i);
        const uint32x4_t pos = vcgeq_f32(x, vdupq_n_f32(0.0f));
        const float32x4_t e_pos = _ZGVnN4v_expf(vnegq_f32(x));
        const float32x4_t e_neg = _ZGVnN4v_expf(x);
        const float32x4_t e = vbslq_f32(pos, e_pos, e_neg);
        const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), e);
        float32x4_t recip = vrecpeq_f32(denom);
        recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
        recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
        const float32x4_t neg_out = vmulq_f32(e, recip);
        vst1q_f32(dst + i, vbslq_f32(pos, recip, neg_out));
    }
#endif
    for (; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
}

void official_aor_swish(const float* src, float* dst, int n) {
    int i = 0;
#if PHYTIUM_AOR_OFFICIAL_AVAILABLE
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(src + i);
        const uint32x4_t pos = vcgeq_f32(x, vdupq_n_f32(0.0f));
        const float32x4_t e_pos = _ZGVnN4v_expf(vnegq_f32(x));
        const float32x4_t e_neg = _ZGVnN4v_expf(x);
        const float32x4_t e = vbslq_f32(pos, e_pos, e_neg);
        const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), e);
        float32x4_t recip = vrecpeq_f32(denom);
        recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
        recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
        const float32x4_t neg_out = vmulq_f32(e, recip);
        const float32x4_t sig = vbslq_f32(pos, recip, neg_out);
        vst1q_f32(dst + i, vmulq_f32(x, sig));
    }
#endif
    for (; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}

void softmax_rows(BatchFn exp_fn, const float* src, float* tmp, float* dst, int rows, int width) {
    for (int r = 0; r < rows; ++r) {
        const float* row = src + r * width;
        float* exp_row = tmp + r * width;
        float maxv = row[0];
        for (int i = 1; i < width; ++i) maxv = std::max(maxv, row[i]);
        for (int i = 0; i < width; ++i) exp_row[i] = row[i] - maxv;
    }
    exp_fn(tmp, tmp, rows * width);
    for (int r = 0; r < rows; ++r) {
        const float* exp_row = tmp + r * width;
        float* out_row = dst + r * width;
        float sum = 0.0f;
        for (int i = 0; i < width; ++i) sum += exp_row[i];
        const float inv_sum = 1.0f / std::max(sum, 1e-12f);
        for (int i = 0; i < width; ++i) out_row[i] = exp_row[i] * inv_sum;
    }
}

void dfl_expectation_rows(BatchFn exp_fn, const float* src, float* tmp, float* dst, int rows, int width) {
    softmax_rows(exp_fn, src, tmp, tmp, rows, width);
    for (int r = 0; r < rows; ++r) {
        const float* row = tmp + r * width;
        float weighted = 0.0f;
        for (int i = 0; i < width; ++i) weighted += row[i] * static_cast<float>(i);
        dst[r] = weighted;
    }
}

BenchRow run_unary(
    const std::string& name,
    const std::string& family,
    const std::string& baseline,
    bool available,
    BatchFn fn,
    const std::vector<float>& input,
    const std::vector<float>& reference,
    int warmup,
    int runs
) {
    BenchRow row;
    row.name = name;
    row.family = family;
    row.baseline = baseline;
    row.available = available;
    if (!available) return row;
    std::vector<float> out(input.size());
    row.stats = bench([&]() { fn(input.data(), out.data(), static_cast<int>(input.size())); }, warmup, runs);
    fn(input.data(), out.data(), static_cast<int>(input.size()));
    row.err = error_stats(reference, out);
    return row;
}

BenchRow run_softmax(
    const std::string& name,
    const std::string& family,
    const std::string& baseline,
    bool available,
    BatchFn exp_fn,
    const std::vector<float>& logits,
    const std::vector<float>& reference,
    int rows,
    int width,
    int warmup,
    int runs
) {
    BenchRow row;
    row.name = name;
    row.family = family;
    row.baseline = baseline;
    row.available = available;
    if (!available) return row;
    std::vector<float> tmp(logits.size());
    std::vector<float> out(logits.size());
    row.stats = bench([&]() { softmax_rows(exp_fn, logits.data(), tmp.data(), out.data(), rows, width); }, warmup, runs);
    softmax_rows(exp_fn, logits.data(), tmp.data(), out.data(), rows, width);
    row.err = error_stats(reference, out);
    return row;
}

BenchRow run_dfl(
    const std::string& name,
    const std::string& family,
    const std::string& baseline,
    bool available,
    BatchFn exp_fn,
    const std::vector<float>& logits,
    const std::vector<float>& reference,
    int rows,
    int width,
    int warmup,
    int runs
) {
    BenchRow row;
    row.name = name;
    row.family = family;
    row.baseline = baseline;
    row.available = available;
    if (!available) return row;
    std::vector<float> tmp(logits.size());
    std::vector<float> out(rows);
    row.stats = bench([&]() { dfl_expectation_rows(exp_fn, logits.data(), tmp.data(), out.data(), rows, width); }, warmup, runs);
    dfl_expectation_rows(exp_fn, logits.data(), tmp.data(), out.data(), rows, width);
    row.err = error_stats(reference, out);
    return row;
}

void print_row(const BenchRow& row, bool last) {
    std::cout << "    {\n";
    std::cout << "      \"name\": \"" << json_escape(row.name) << "\",\n";
    std::cout << "      \"family\": \"" << json_escape(row.family) << "\",\n";
    std::cout << "      \"baseline\": \"" << json_escape(row.baseline) << "\",\n";
    std::cout << "      \"available\": " << (row.available ? "true" : "false") << ",\n";
    std::cout << "      \"mean_ms\": " << row.stats.mean_ms << ",\n";
    std::cout << "      \"p50_ms\": " << row.stats.p50_ms << ",\n";
    std::cout << "      \"p95_ms\": " << row.stats.p95_ms << ",\n";
    std::cout << "      \"max_abs_error\": " << row.err.max_abs << ",\n";
    std::cout << "      \"mean_abs_error\": " << row.err.mean_abs << ",\n";
    std::cout << "      \"rms_abs_error\": " << row.err.rms_abs << "\n";
    std::cout << "    }" << (last ? "\n" : ",\n");
}

} // namespace

int main() {
    const int n = env_int("PHYTIUM_AOR_N", 262144);
    const int rows = env_int("PHYTIUM_AOR_ROWS", 32768);
    const int softmax80_rows = env_int("PHYTIUM_AOR_SOFTMAX80_ROWS", 8192);
    const int warmup = env_int("PHYTIUM_AOR_WARMUP", 10);
    const int runs = env_int("PHYTIUM_AOR_RUNS", 80);

    std::mt19937 rng(20260617);
    std::uniform_real_distribution<float> exp_neg_dist(-10.0f, 0.0f);
    std::uniform_real_distribution<float> logit_dist(-6.0f, 6.0f);
    std::normal_distribution<float> swish_dist(0.0f, 2.5f);

    std::vector<float> exp_neg(n);
    std::vector<float> logits(n);
    std::vector<float> swish_in(n);
    for (float& v : exp_neg) v = exp_neg_dist(rng);
    for (float& v : logits) v = logit_dist(rng);
    for (float& v : swish_in) v = std::max(-8.0f, std::min(8.0f, swish_dist(rng)));

    std::vector<float> exp_ref(n);
    std::vector<float> sigmoid_ref(n);
    std::vector<float> swish_ref(n);
    scalar_exp(exp_neg.data(), exp_ref.data(), n);
    scalar_sigmoid(logits.data(), sigmoid_ref.data(), n);
    scalar_swish(swish_in.data(), swish_ref.data(), n);

    std::vector<BenchRow> rows_out;
    rows_out.push_back(run_unary("scalar_exp_neg", "exp_neg", "reference", true, scalar_exp, exp_neg, exp_ref, warmup, runs));
    rows_out.push_back(run_unary("ncnn_exp_ps_neg", "exp_neg", "scalar_exp_neg", true, ncnn_exp_batch, exp_neg, exp_ref, warmup, runs));
    rows_out.push_back(run_unary("inline_aor_exp_neg", "exp_neg", "ncnn_exp_ps_neg", true, inline_aor_exp_neg, exp_neg, exp_ref, warmup, runs));
    rows_out.push_back(run_unary("official_aor_expf_neg", "exp_neg", "ncnn_exp_ps_neg", PHYTIUM_AOR_OFFICIAL_AVAILABLE, official_aor_exp, exp_neg, exp_ref, warmup, runs));
    rows_out.push_back(run_unary("official_aor_expf_1u_neg", "exp_neg", "ncnn_exp_ps_neg", PHYTIUM_AOR_OFFICIAL_AVAILABLE, official_aor_exp_1u, exp_neg, exp_ref, warmup, runs));

    rows_out.push_back(run_unary("scalar_sigmoid", "sigmoid", "reference", true, scalar_sigmoid, logits, sigmoid_ref, warmup, runs));
    rows_out.push_back(run_unary("ncnn_sigmoid_ps", "sigmoid", "scalar_sigmoid", true, ncnn_sigmoid_batch, logits, sigmoid_ref, warmup, runs));
    rows_out.push_back(run_unary("inline_aor_sigmoid", "sigmoid", "ncnn_sigmoid_ps", true, inline_aor_sigmoid, logits, sigmoid_ref, warmup, runs));
    rows_out.push_back(run_unary("official_aor_sigmoid", "sigmoid", "ncnn_sigmoid_ps", PHYTIUM_AOR_OFFICIAL_AVAILABLE, official_aor_sigmoid, logits, sigmoid_ref, warmup, runs));

    rows_out.push_back(run_unary("scalar_swish", "swish", "reference", true, scalar_swish, swish_in, swish_ref, warmup, runs));
    rows_out.push_back(run_unary("ncnn_swish_sigmoid_ps", "swish", "scalar_swish", true, ncnn_swish_batch, swish_in, swish_ref, warmup, runs));
    rows_out.push_back(run_unary("inline_aor_swish", "swish", "ncnn_swish_sigmoid_ps", true, inline_aor_swish, swish_in, swish_ref, warmup, runs));
    rows_out.push_back(run_unary("official_aor_swish", "swish", "ncnn_swish_sigmoid_ps", PHYTIUM_AOR_OFFICIAL_AVAILABLE, official_aor_swish, swish_in, swish_ref, warmup, runs));

    for (int width : {10, 12, 16, 80}) {
        const int this_rows = width == 80 ? softmax80_rows : rows;
        std::vector<float> softmax_logits(this_rows * width);
        for (float& v : softmax_logits) v = logit_dist(rng) * 0.5f;
        std::vector<float> tmp(softmax_logits.size());
        std::vector<float> softmax_ref(softmax_logits.size());
        softmax_rows(scalar_exp, softmax_logits.data(), tmp.data(), softmax_ref.data(), this_rows, width);
        const std::string family = "softmax" + std::to_string(width);
        rows_out.push_back(run_softmax("scalar_" + family, family, "reference", true, scalar_exp, softmax_logits, softmax_ref, this_rows, width, warmup, runs));
        rows_out.push_back(run_softmax("ncnn_" + family, family, "scalar_" + family, true, ncnn_exp_batch, softmax_logits, softmax_ref, this_rows, width, warmup, runs));
        rows_out.push_back(run_softmax("inline_aor_" + family, family, "ncnn_" + family, true, inline_aor_exp_neg, softmax_logits, softmax_ref, this_rows, width, warmup, runs));
        rows_out.push_back(run_softmax("official_aor_" + family, family, "ncnn_" + family, PHYTIUM_AOR_OFFICIAL_AVAILABLE, official_aor_exp, softmax_logits, softmax_ref, this_rows, width, warmup, runs));
    }

    for (int width : {10, 12, 16}) {
        std::vector<float> dfl_logits(rows * width);
        for (float& v : dfl_logits) v = logit_dist(rng) * 0.5f;
        std::vector<float> tmp(dfl_logits.size());
        std::vector<float> dfl_ref(rows);
        dfl_expectation_rows(scalar_exp, dfl_logits.data(), tmp.data(), dfl_ref.data(), rows, width);
        const std::string family = "dfl" + std::to_string(width);
        rows_out.push_back(run_dfl("scalar_" + family, family, "reference", true, scalar_exp, dfl_logits, dfl_ref, rows, width, warmup, runs));
        rows_out.push_back(run_dfl("ncnn_" + family, family, "scalar_" + family, true, ncnn_exp_batch, dfl_logits, dfl_ref, rows, width, warmup, runs));
        rows_out.push_back(run_dfl("inline_aor_" + family, family, "ncnn_" + family, true, inline_aor_exp_neg, dfl_logits, dfl_ref, rows, width, warmup, runs));
        rows_out.push_back(run_dfl("official_aor_" + family, family, "ncnn_" + family, PHYTIUM_AOR_OFFICIAL_AVAILABLE, official_aor_exp, dfl_logits, dfl_ref, rows, width, warmup, runs));
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"config\": {"
              << "\"n\": " << n
              << ", \"rows\": " << rows
              << ", \"softmax80_rows\": " << softmax80_rows
              << ", \"warmup\": " << warmup
              << ", \"runs\": " << runs
              << ", \"has_neon\": " << (PHYTIUM_FASTMATH_HAS_NEON ? "true" : "false")
              << ", \"has_official_aor\": " << (PHYTIUM_AOR_OFFICIAL_AVAILABLE ? "true" : "false")
              << "},\n";
    std::cout << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < rows_out.size(); ++i) print_row(rows_out[i], i + 1 == rows_out.size());
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}

