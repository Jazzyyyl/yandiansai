#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PHYTIUM_HAS_NEON 1
#else
#define PHYTIUM_HAS_NEON 0
#endif

namespace {

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct ErrorStats {
    double mae = 0.0;
    double p95_abs = 0.0;
    double p99_abs = 0.0;
    double max_abs = 0.0;
    double cosine = 0.0;
};

std::string arg_value(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int int_arg(int argc, char** argv, const char* key, int fallback) {
    return std::atoi(arg_value(argc, argv, key, std::to_string(fallback).c_str()).c_str());
}

uint32_t lcg_next(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

float uniform01(uint32_t& state) {
    return static_cast<float>((lcg_next(state) >> 8) & 0x00ffffffu) / static_cast<float>(0x01000000u);
}

float clampf(float x, float lo, float hi) {
    return std::max(lo, std::min(hi, x));
}

void fill_input(std::vector<float>& input, const std::string& dist, uint32_t seed) {
    uint32_t state = seed;
    for (size_t i = 0; i < input.size(); ++i) {
        if (dist == "uniform") {
            input[i] = uniform01(state) * 16.0f - 8.0f;
        } else if (dist == "normal") {
            float acc = 0.0f;
            for (int k = 0; k < 12; ++k) {
                acc += uniform01(state);
            }
            input[i] = clampf((acc - 6.0f) * 1.5f, -8.0f, 8.0f);
        } else {
            // Activation-like deterministic mixture: many small values, some saturated tails.
            const float u = uniform01(state);
            const float v = uniform01(state) * 2.0f - 1.0f;
            if (u < 0.70f) {
                input[i] = 2.0f * v;
            } else if (u < 0.90f) {
                input[i] = 4.0f * v;
            } else {
                input[i] = 8.0f * v;
            }
        }
    }
}

Stats summarize(std::vector<double> values) {
    if (values.empty()) {
        return {};
    }
    std::sort(values.begin(), values.end());
    double sum = 0.0;
    for (double v : values) {
        sum += v;
    }
    auto pct = [&](double p) {
        const double pos = (values.size() - 1) * p;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, values.size() - 1);
        const double frac = pos - static_cast<double>(lo);
        return values[lo] * (1.0 - frac) + values[hi] * frac;
    };
    return {sum / values.size(), pct(0.50), pct(0.95), values.front(), values.back()};
}

float exact_silu_value(float x) {
    return x / (1.0f + std::exp(-x));
}

float hardswish_value(float x) {
    return x * clampf(x + 3.0f, 0.0f, 6.0f) * (1.0f / 6.0f);
}

float rank_rational_silu_value(float x) {
    const float sig = 0.5f * (x / (1.0f + std::fabs(x)) + 1.0f);
    return x * sig;
}

float pwl_silu_value(float x) {
    const float sig = clampf(0.5f + 0.125f * x, 0.0f, 1.0f);
    return x * sig;
}

float pwl10_sigmoid_value(float x) {
    static const float breaks[11] = {-6.0f, -4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f};
    static const float slopes[10] = {
        0.0077567934f,
        0.0294396632f,
        0.0717770488f,
        0.1497384993f,
        0.2310585786f,
        0.2310585786f,
        0.1497384993f,
        0.0717770488f,
        0.0294396632f,
        0.0077567934f,
    };
    static const float intercepts[10] = {
        0.0490133836f,
        0.1357448628f,
        0.2627570197f,
        0.4186799207f,
        0.5000000000f,
        0.5000000000f,
        0.5813200793f,
        0.7372429803f,
        0.8642551372f,
        0.9509866164f,
    };
    if (x <= breaks[0]) {
        return 0.0f;
    }
    if (x >= breaks[10]) {
        return 1.0f;
    }
    for (int i = 0; i < 10; ++i) {
        if (x < breaks[i + 1]) {
            return slopes[i] * x + intercepts[i];
        }
    }
    return 1.0f;
}

float pwl10_silu_value(float x) {
    return x * pwl10_sigmoid_value(x);
}

void exact_silu_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = exact_silu_value(in[i]);
    }
}

void hardswish_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = hardswish_value(in[i]);
    }
}

void rank_rational_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = rank_rational_silu_value(in[i]);
    }
}

void pwl_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = pwl_silu_value(in[i]);
    }
}

void pwl10_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = pwl10_silu_value(in[i]);
    }
}

#if PHYTIUM_HAS_NEON
void hardswish_neon(const float* in, float* out, size_t n) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t three = vdupq_n_f32(3.0f);
    const float32x4_t six = vdupq_n_f32(6.0f);
    const float32x4_t inv6 = vdupq_n_f32(1.0f / 6.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(in + i);
        const float32x4_t relu6 = vminq_f32(vmaxq_f32(vaddq_f32(x, three), zero), six);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(x, relu6), inv6));
    }
    for (; i < n; ++i) {
        out[i] = hardswish_value(in[i]);
    }
}

void rank_rational_neon(const float* in, float* out, size_t n) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(in + i);
        const float32x4_t denom = vaddq_f32(one, vabsq_f32(x));
        float32x4_t recip = vrecpeq_f32(denom);
        recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
        recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
        const float32x4_t sig = vmlaq_f32(half, vmulq_f32(x, recip), half);
        vst1q_f32(out + i, vmulq_f32(x, sig));
    }
    for (; i < n; ++i) {
        out[i] = rank_rational_silu_value(in[i]);
    }
}

void pwl_neon(const float* in, float* out, size_t n) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t slope = vdupq_n_f32(0.125f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(in + i);
        const float32x4_t sig = vminq_f32(vmaxq_f32(vmlaq_f32(half, x, slope), zero), one);
        vst1q_f32(out + i, vmulq_f32(x, sig));
    }
    for (; i < n; ++i) {
        out[i] = pwl_silu_value(in[i]);
    }
}

void pwl10_neon(const float* in, float* out, size_t n) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    static const float breaks[11] = {-6.0f, -4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f};
    static const float slopes[10] = {
        0.0077567934f,
        0.0294396632f,
        0.0717770488f,
        0.1497384993f,
        0.2310585786f,
        0.2310585786f,
        0.1497384993f,
        0.0717770488f,
        0.0294396632f,
        0.0077567934f,
    };
    static const float intercepts[10] = {
        0.0490133836f,
        0.1357448628f,
        0.2627570197f,
        0.4186799207f,
        0.5000000000f,
        0.5000000000f,
        0.5813200793f,
        0.7372429803f,
        0.8642551372f,
        0.9509866164f,
    };
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(in + i);
        float32x4_t sig = vbslq_f32(vcgeq_f32(x, vdupq_n_f32(breaks[10])), one, zero);
        for (int seg = 0; seg < 10; ++seg) {
            const uint32x4_t ge_lo = vcgeq_f32(x, vdupq_n_f32(breaks[seg]));
            const uint32x4_t lt_hi = vcltq_f32(x, vdupq_n_f32(breaks[seg + 1]));
            const uint32x4_t mask = vandq_u32(ge_lo, lt_hi);
            const float32x4_t y = vmlaq_n_f32(vdupq_n_f32(intercepts[seg]), x, slopes[seg]);
            sig = vbslq_f32(mask, y, sig);
        }
        vst1q_f32(out + i, vmulq_f32(x, sig));
    }
    for (; i < n; ++i) {
        out[i] = pwl10_silu_value(in[i]);
    }
}
#else
void hardswish_neon(const float* in, float* out, size_t n) { hardswish_scalar(in, out, n); }
void rank_rational_neon(const float* in, float* out, size_t n) { rank_rational_scalar(in, out, n); }
void pwl_neon(const float* in, float* out, size_t n) { pwl_scalar(in, out, n); }
void pwl10_neon(const float* in, float* out, size_t n) { pwl10_scalar(in, out, n); }
#endif

using Kernel = void (*)(const float*, float*, size_t);

double bench_kernel(Kernel kernel, const std::vector<float>& input, std::vector<float>& output, int iters) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        kernel(input.data(), output.data(), input.size());
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ms / static_cast<double>(std::max(1, iters));
}

ErrorStats error_stats(const std::vector<float>& ref, const std::vector<float>& pred) {
    std::vector<double> abs_err;
    abs_err.reserve(ref.size());
    double sum_abs = 0.0;
    double dot = 0.0;
    double ref2 = 0.0;
    double pred2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double p = pred[i];
        const double e = std::fabs(r - p);
        abs_err.push_back(e);
        sum_abs += e;
        max_abs = std::max(max_abs, e);
        dot += r * p;
        ref2 += r * r;
        pred2 += p * p;
    }
    std::sort(abs_err.begin(), abs_err.end());
    auto pct = [&](double q) {
        const double pos = (abs_err.size() - 1) * q;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, abs_err.size() - 1);
        const double frac = pos - static_cast<double>(lo);
        return abs_err[lo] * (1.0 - frac) + abs_err[hi] * frac;
    };
    const double cosine = dot / (std::sqrt(ref2 * pred2) + 1e-12);
    return {sum_abs / ref.size(), pct(0.95), pct(0.99), max_abs, cosine};
}

void print_stats(const Stats& s) {
    std::cout << "\"mean_ms\":" << s.mean_ms
              << ",\"p50_ms\":" << s.p50_ms
              << ",\"p95_ms\":" << s.p95_ms
              << ",\"min_ms\":" << s.min_ms
              << ",\"max_ms\":" << s.max_ms;
}

void print_error(const ErrorStats& e) {
    std::cout << "\"mae\":" << e.mae
              << ",\"p95_abs\":" << e.p95_abs
              << ",\"p99_abs\":" << e.p99_abs
              << ",\"max_abs\":" << e.max_abs
              << ",\"cosine\":" << e.cosine;
}

} // namespace

int main(int argc, char** argv) {
    const int elements = int_arg(argc, argv, "--elements", 1 << 20);
    const int iters = int_arg(argc, argv, "--iters", 100);
    const int repeats = int_arg(argc, argv, "--repeats", 5);
    const int seed = int_arg(argc, argv, "--seed", 20260616);
    const std::string dist = arg_value(argc, argv, "--dist", "activation_like");
    if (elements <= 0 || iters <= 0 || repeats <= 0) {
        std::cerr << "Usage: ncnn_activation_bench [--elements N --iters N --repeats N --dist uniform|normal|activation_like]\n";
        return 2;
    }

    std::vector<float> input(static_cast<size_t>(elements));
    std::vector<float> output(static_cast<size_t>(elements));
    std::vector<float> reference(static_cast<size_t>(elements));
    fill_input(input, dist, static_cast<uint32_t>(seed));
    exact_silu_scalar(input.data(), reference.data(), input.size());

    struct Variant {
        const char* name;
        Kernel kernel;
    };
    const std::vector<Variant> variants = {
        {"exact_silu_scalar", exact_silu_scalar},
        {"hardswish_scalar", hardswish_scalar},
        {"hardswish_neon", hardswish_neon},
        {"rank_rational_scalar", rank_rational_scalar},
        {"rank_rational_neon", rank_rational_neon},
        {"pwl_scalar", pwl_scalar},
        {"pwl_neon", pwl_neon},
        {"pwl10_scalar", pwl10_scalar},
        {"pwl10_neon", pwl10_neon},
    };

    std::cout << "{\n"
              << "\"elements\":" << elements << ",\n"
              << "\"iters\":" << iters << ",\n"
              << "\"repeats\":" << repeats << ",\n"
              << "\"seed\":" << seed << ",\n"
              << "\"dist\":\"" << dist << "\",\n"
              << "\"has_neon\":" << (PHYTIUM_HAS_NEON ? "true" : "false") << ",\n"
              << "\"variants\":[\n";

    double exact_mean = 0.0;
    bool first = true;
    for (const Variant& variant : variants) {
        std::vector<double> times;
        times.reserve(static_cast<size_t>(repeats));
        for (int r = 0; r < repeats; ++r) {
            times.push_back(bench_kernel(variant.kernel, input, output, iters));
        }
        variant.kernel(input.data(), output.data(), input.size());
        const Stats timing = summarize(times);
        const ErrorStats err = error_stats(reference, output);
        if (std::string(variant.name) == "exact_silu_scalar") {
            exact_mean = timing.mean_ms;
        }
        if (!first) {
            std::cout << ",\n";
        }
        first = false;
        std::cout << "{"
                  << "\"name\":\"" << variant.name << "\",";
        print_stats(timing);
        std::cout << ",\"speedup_vs_exact\":" << (timing.mean_ms > 0.0 ? exact_mean / timing.mean_ms : 0.0)
                  << ",";
        print_error(err);
        std::cout << "}";
    }
    std::cout << "\n]\n}\n";
    return 0;
}

