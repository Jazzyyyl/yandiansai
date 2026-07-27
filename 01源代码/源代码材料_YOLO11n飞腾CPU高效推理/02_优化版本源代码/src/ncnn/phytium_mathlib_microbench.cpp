#include "phytium_fast_math.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using VecUnaryFn = void (*)(const float*, float*, int);

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
};

struct ErrorStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
};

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

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end == value || parsed <= 0) return fallback;
    return static_cast<int>(parsed);
}

const char* env_str(const char* name) {
    const char* value = std::getenv(name);
    return value && *value ? value : nullptr;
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
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return summarize(std::move(values));
}

ErrorStats error_stats(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrorStats err;
    if (ref.empty() || ref.size() != got.size()) return err;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double abs_err = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        err.max_abs = std::max(err.max_abs, abs_err);
        sum += abs_err;
    }
    err.mean_abs = sum / ref.size();
    return err;
}

void scalar_exp(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = std::exp(src[i]);
}

void bit_fast_exp(const float* src, float* dst, int n) {
    phytium::fastmath::exp_batch_bit(src, dst, n);
}

void aor_advsimd_exp(const float* src, float* dst, int n) {
    phytium::fastmath::exp_batch_aor(src, dst, n);
}

void scalar_sigmoid(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
}

void fast_sigmoid_rank(const float* src, float* dst, int n) {
    phytium::fastmath::sigmoid_batch_rank(src, dst, n);
}

void fast_sigmoid_poly5(const float* src, float* dst, int n) {
    phytium::fastmath::sigmoid_batch_poly5(src, dst, n);
}

void aor_sigmoid(const float* src, float* dst, int n) {
    phytium::fastmath::sigmoid_batch_aor(src, dst, n);
}

void fast_sigmoid_tanh(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = 0.5f * (std::tanh(0.5f * src[i]) + 1.0f);
}

void dfl_expectation_scalar(const float* logits, float* dst, int groups, int regmax) {
    for (int g = 0; g < groups; ++g) {
        const float* row = logits + g * regmax;
        float maxv = row[0];
        for (int i = 1; i < regmax; ++i) maxv = std::max(maxv, row[i]);
        float sum = 0.0f;
        float weighted = 0.0f;
        for (int i = 0; i < regmax; ++i) {
            float e = std::exp(row[i] - maxv);
            sum += e;
            weighted += e * static_cast<float>(i);
        }
        dst[g] = weighted / std::max(sum, 1e-12f);
    }
}

void dfl_expectation_with_exp_fn(
    VecUnaryFn exp_fn,
    const float* logits,
    float* tmp,
    float* dst,
    int groups,
    int regmax
) {
    for (int g = 0; g < groups; ++g) {
        const float* row = logits + g * regmax;
        float* out = tmp + g * regmax;
        float maxv = row[0];
        for (int i = 1; i < regmax; ++i) maxv = std::max(maxv, row[i]);
        for (int i = 0; i < regmax; ++i) out[i] = row[i] - maxv;
    }
    exp_fn(tmp, tmp, groups * regmax);
    for (int g = 0; g < groups; ++g) {
        const float* row = tmp + g * regmax;
        float sum = 0.0f;
        float weighted = 0.0f;
        for (int i = 0; i < regmax; ++i) {
            sum += row[i];
            weighted += row[i] * static_cast<float>(i);
        }
        dst[g] = weighted / std::max(sum, 1e-12f);
    }
}

struct VendorLib {
    void* handle = nullptr;
    std::string lib;
    std::string exp_symbol;
    std::string sigmoid_symbol;
    VecUnaryFn exp_fn = nullptr;
    VecUnaryFn sigmoid_fn = nullptr;
    std::string error;

    ~VendorLib() {
        if (handle) dlclose(handle);
    }
};

VendorLib load_vendor() {
    VendorLib vendor;
    const char* lib = env_str("PHYTIUM_VML_LIB");
    if (!lib) {
        vendor.error = "PHYTIUM_VML_LIB not set";
        return vendor;
    }
    vendor.lib = lib;
    vendor.handle = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!vendor.handle) {
        vendor.error = dlerror();
        return vendor;
    }
    if (const char* symbol = env_str("PHYTIUM_VML_EXP_SYMBOL")) {
        vendor.exp_symbol = symbol;
        vendor.exp_fn = reinterpret_cast<VecUnaryFn>(dlsym(vendor.handle, symbol));
    }
    if (const char* symbol = env_str("PHYTIUM_VML_SIGMOID_SYMBOL")) {
        vendor.sigmoid_symbol = symbol;
        vendor.sigmoid_fn = reinterpret_cast<VecUnaryFn>(dlsym(vendor.handle, symbol));
    }
    return vendor;
}

void print_stats_json(const std::string& name, const Stats& stats, const ErrorStats* err = nullptr) {
    std::cout << "    \"" << json_escape(name) << "\": {";
    std::cout << "\"mean_ms\": " << stats.mean_ms
              << ", \"p50_ms\": " << stats.p50_ms
              << ", \"p95_ms\": " << stats.p95_ms;
    if (err) {
        std::cout << ", \"max_abs_error\": " << err->max_abs
                  << ", \"mean_abs_error\": " << err->mean_abs;
    }
    std::cout << "}";
}

} // namespace

int main() {
    const int n = env_int("PHYTIUM_MATH_N", 65536);
    const int dfl_groups = env_int("PHYTIUM_DFL_GROUPS", 8192);
    const int regmax = env_int("PHYTIUM_DFL_REGMAX", 12);
    const int warmup = env_int("PHYTIUM_MATH_WARMUP", 10);
    const int runs = env_int("PHYTIUM_MATH_RUNS", 50);

    std::mt19937 rng(20260616);
    std::uniform_real_distribution<float> sigmoid_dist(-6.0f, 6.0f);
    std::uniform_real_distribution<float> exp_dist(-10.0f, 0.0f);
    std::vector<float> sigmoid_input(n);
    std::vector<float> exp_input(n);
    std::vector<float> out(n);
    std::vector<float> ref(n);
    for (float& v : sigmoid_input) v = sigmoid_dist(rng);
    for (float& v : exp_input) v = exp_dist(rng);

    std::vector<float> dfl_logits(dfl_groups * regmax);
    std::vector<float> dfl_ref(dfl_groups);
    std::vector<float> dfl_out(dfl_groups);
    std::vector<float> dfl_tmp(dfl_groups * regmax);
    for (float& v : dfl_logits) v = sigmoid_dist(rng) * 0.5f;

    VendorLib vendor = load_vendor();

    Stats scalar_exp_stats = bench([&]() { scalar_exp(exp_input.data(), out.data(), n); }, warmup, runs);
    scalar_exp(exp_input.data(), ref.data(), n);
    Stats bit_exp_stats = bench([&]() { bit_fast_exp(exp_input.data(), out.data(), n); }, warmup, runs);
    bit_fast_exp(exp_input.data(), out.data(), n);
    ErrorStats bit_exp_err = error_stats(ref, out);
    Stats aor_exp_stats = bench([&]() { aor_advsimd_exp(exp_input.data(), out.data(), n); }, warmup, runs);
    aor_advsimd_exp(exp_input.data(), out.data(), n);
    ErrorStats aor_exp_err = error_stats(ref, out);

    Stats scalar_sigmoid_stats = bench([&]() { scalar_sigmoid(sigmoid_input.data(), out.data(), n); }, warmup, runs);
    scalar_sigmoid(sigmoid_input.data(), ref.data(), n);
    Stats fast_sigmoid_stats = bench([&]() { fast_sigmoid_tanh(sigmoid_input.data(), out.data(), n); }, warmup, runs);
    fast_sigmoid_tanh(sigmoid_input.data(), out.data(), n);
    ErrorStats fast_sigmoid_err = error_stats(ref, out);
    Stats rank_sigmoid_stats = bench([&]() { fast_sigmoid_rank(sigmoid_input.data(), out.data(), n); }, warmup, runs);
    fast_sigmoid_rank(sigmoid_input.data(), out.data(), n);
    ErrorStats rank_sigmoid_err = error_stats(ref, out);
    Stats poly_sigmoid_stats = bench([&]() { fast_sigmoid_poly5(sigmoid_input.data(), out.data(), n); }, warmup, runs);
    fast_sigmoid_poly5(sigmoid_input.data(), out.data(), n);
    ErrorStats poly_sigmoid_err = error_stats(ref, out);
    Stats aor_sigmoid_stats = bench([&]() { aor_sigmoid(sigmoid_input.data(), out.data(), n); }, warmup, runs);
    aor_sigmoid(sigmoid_input.data(), out.data(), n);
    ErrorStats aor_sigmoid_err = error_stats(ref, out);

    Stats dfl_scalar_stats = bench(
        [&]() { dfl_expectation_scalar(dfl_logits.data(), dfl_out.data(), dfl_groups, regmax); },
        warmup,
        runs
    );
    dfl_expectation_scalar(dfl_logits.data(), dfl_ref.data(), dfl_groups, regmax);

    Stats dfl_bit_stats = bench(
        [&]() {
            dfl_expectation_with_exp_fn(
                bit_fast_exp,
                dfl_logits.data(),
                dfl_tmp.data(),
                dfl_out.data(),
                dfl_groups,
                regmax
            );
        },
        warmup,
        runs
    );
    dfl_expectation_with_exp_fn(
        bit_fast_exp,
        dfl_logits.data(),
        dfl_tmp.data(),
        dfl_out.data(),
        dfl_groups,
        regmax
    );
    ErrorStats dfl_bit_err = error_stats(dfl_ref, dfl_out);

    Stats dfl_aor_stats = bench(
        [&]() {
            dfl_expectation_with_exp_fn(
                aor_advsimd_exp,
                dfl_logits.data(),
                dfl_tmp.data(),
                dfl_out.data(),
                dfl_groups,
                regmax
            );
        },
        warmup,
        runs
    );
    dfl_expectation_with_exp_fn(
        aor_advsimd_exp,
        dfl_logits.data(),
        dfl_tmp.data(),
        dfl_out.data(),
        dfl_groups,
        regmax
    );
    ErrorStats dfl_aor_err = error_stats(dfl_ref, dfl_out);

    bool vendor_exp_ok = vendor.exp_fn != nullptr;
    bool vendor_sigmoid_ok = vendor.sigmoid_fn != nullptr;
    Stats vendor_exp_stats;
    Stats vendor_sigmoid_stats;
    Stats vendor_dfl_stats;
    ErrorStats vendor_exp_err;
    ErrorStats vendor_sigmoid_err;
    ErrorStats vendor_dfl_err;

    if (vendor_exp_ok) {
        vendor_exp_stats = bench([&]() { vendor.exp_fn(exp_input.data(), out.data(), n); }, warmup, runs);
        vendor.exp_fn(exp_input.data(), out.data(), n);
        scalar_exp(exp_input.data(), ref.data(), n);
        vendor_exp_err = error_stats(ref, out);

        vendor_dfl_stats = bench(
            [&]() {
                dfl_expectation_with_exp_fn(
                    vendor.exp_fn,
                    dfl_logits.data(),
                    dfl_tmp.data(),
                    dfl_out.data(),
                    dfl_groups,
                    regmax
                );
            },
            warmup,
            runs
        );
        dfl_expectation_with_exp_fn(
            vendor.exp_fn,
            dfl_logits.data(),
            dfl_tmp.data(),
            dfl_out.data(),
            dfl_groups,
            regmax
        );
        vendor_dfl_err = error_stats(dfl_ref, dfl_out);
    }

    if (vendor_sigmoid_ok) {
        vendor_sigmoid_stats = bench([&]() { vendor.sigmoid_fn(sigmoid_input.data(), out.data(), n); }, warmup, runs);
        vendor.sigmoid_fn(sigmoid_input.data(), out.data(), n);
        scalar_sigmoid(sigmoid_input.data(), ref.data(), n);
        vendor_sigmoid_err = error_stats(ref, out);
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"config\": {"
              << "\"n\": " << n
              << ", \"dfl_groups\": " << dfl_groups
              << ", \"regmax\": " << regmax
              << ", \"warmup\": " << warmup
              << ", \"runs\": " << runs
              << "},\n";
    std::cout << "  \"vendor\": {"
              << "\"lib\": \"" << json_escape(vendor.lib) << "\""
              << ", \"error\": \"" << json_escape(vendor.error) << "\""
              << ", \"exp_symbol\": \"" << json_escape(vendor.exp_symbol) << "\""
              << ", \"sigmoid_symbol\": \"" << json_escape(vendor.sigmoid_symbol) << "\""
              << ", \"exp_available\": " << (vendor_exp_ok ? "true" : "false")
              << ", \"sigmoid_available\": " << (vendor_sigmoid_ok ? "true" : "false")
              << "},\n";
    std::cout << "  \"benchmarks\": {\n";
    print_stats_json("scalar_exp", scalar_exp_stats);
    std::cout << ",\n";
    print_stats_json("bit_fast_exp_neg", bit_exp_stats, &bit_exp_err);
    std::cout << ",\n";
    print_stats_json("aor_advsimd_exp_neg", aor_exp_stats, &aor_exp_err);
    std::cout << ",\n";
    print_stats_json("scalar_sigmoid", scalar_sigmoid_stats);
    std::cout << ",\n";
    print_stats_json("fast_sigmoid_tanh", fast_sigmoid_stats, &fast_sigmoid_err);
    std::cout << ",\n";
    print_stats_json("fast_sigmoid_rank", rank_sigmoid_stats, &rank_sigmoid_err);
    std::cout << ",\n";
    print_stats_json("fast_sigmoid_poly5", poly_sigmoid_stats, &poly_sigmoid_err);
    std::cout << ",\n";
    print_stats_json("aor_sigmoid", aor_sigmoid_stats, &aor_sigmoid_err);
    std::cout << ",\n";
    print_stats_json("dfl_expectation_scalar", dfl_scalar_stats);
    std::cout << ",\n";
    print_stats_json("dfl_expectation_bit_fast_exp", dfl_bit_stats, &dfl_bit_err);
    std::cout << ",\n";
    print_stats_json("dfl_expectation_aor_exp", dfl_aor_stats, &dfl_aor_err);
    if (vendor_exp_ok) {
        std::cout << ",\n";
        print_stats_json("vendor_exp", vendor_exp_stats, &vendor_exp_err);
        std::cout << ",\n";
        print_stats_json("dfl_expectation_vendor_exp", vendor_dfl_stats, &vendor_dfl_err);
    }
    if (vendor_sigmoid_ok) {
        std::cout << ",\n";
        print_stats_json("vendor_sigmoid", vendor_sigmoid_stats, &vendor_sigmoid_err);
    }
    std::cout << "\n  }\n";
    std::cout << "}\n";
    return 0;
}

