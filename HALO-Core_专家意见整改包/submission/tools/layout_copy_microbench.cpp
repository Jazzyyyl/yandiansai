#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PHYT_HAS_NEON 1
#else
#define PHYT_HAS_NEON 0
#endif

namespace {

struct ShapeCase {
    const char* name;
    const char* op;
    int w;
    int h;
    int c;
    int elempack;
    int segments;
    int elem_size;
};

struct BenchResult {
    std::string shape;
    std::string op;
    std::string kernel;
    int bytes_per_iter = 0;
    int runs = 0;
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double gbps = 0.0;
    uint64_t checksum = 0;
};

using CopyFn = void (*)(const uint8_t*, uint8_t*, size_t);

void copy_memcpy(const uint8_t* src, uint8_t* dst, size_t bytes) {
    std::memcpy(dst, src, bytes);
}

void copy_scalar64(const uint8_t* src, uint8_t* dst, size_t bytes) {
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= bytes; i += sizeof(uint64_t)) {
        uint64_t v;
        std::memcpy(&v, src + i, sizeof(v));
        std::memcpy(dst + i, &v, sizeof(v));
    }
    for (; i < bytes; ++i) {
        dst[i] = src[i];
    }
}

void copy_neon128(const uint8_t* src, uint8_t* dst, size_t bytes) {
#if PHYT_HAS_NEON
    size_t i = 0;
    for (; i + 16 <= bytes; i += 16) {
        const uint8x16_t v = vld1q_u8(src + i);
        vst1q_u8(dst + i, v);
    }
    for (; i < bytes; ++i) {
        dst[i] = src[i];
    }
#else
    copy_memcpy(src, dst, bytes);
#endif
}

void copy_neon512(const uint8_t* src, uint8_t* dst, size_t bytes) {
#if PHYT_HAS_NEON
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        const uint8x16_t v0 = vld1q_u8(src + i);
        const uint8x16_t v1 = vld1q_u8(src + i + 16);
        const uint8x16_t v2 = vld1q_u8(src + i + 32);
        const uint8x16_t v3 = vld1q_u8(src + i + 48);
        vst1q_u8(dst + i, v0);
        vst1q_u8(dst + i + 16, v1);
        vst1q_u8(dst + i + 32, v2);
        vst1q_u8(dst + i + 48, v3);
    }
    for (; i < bytes; ++i) {
        dst[i] = src[i];
    }
#else
    copy_memcpy(src, dst, bytes);
#endif
}

double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

uint64_t checksum_bytes(const std::vector<uint8_t>& data) {
    uint64_t acc = 1469598103934665603ull;
    for (size_t i = 0; i < data.size(); i += 4099) {
        acc ^= data[i];
        acc *= 1099511628211ull;
    }
    return acc;
}

BenchResult run_case(const ShapeCase& sc, const std::string& kernel, CopyFn fn, int warmup, int runs) {
    const size_t segment_bytes = static_cast<size_t>(sc.w) * sc.h * sc.c * sc.elempack * sc.elem_size;
    const size_t total_bytes = segment_bytes * sc.segments;
    std::vector<uint8_t> src(total_bytes + 64);
    std::vector<uint8_t> dst(total_bytes + 64);
    std::mt19937 rng(20260617);
    std::uniform_int_distribution<int> dist(0, 255);
    for (uint8_t& v : src) {
        v = static_cast<uint8_t>(dist(rng));
    }

    auto one_iter = [&]() {
        for (int s = 0; s < sc.segments; ++s) {
            const size_t off = static_cast<size_t>(s) * segment_bytes;
            fn(src.data() + off, dst.data() + off, segment_bytes);
        }
    };

    for (int i = 0; i < warmup; ++i) {
        one_iter();
    }

    std::vector<double> times;
    times.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        const double t0 = now_ms();
        one_iter();
        const double t1 = now_ms();
        times.push_back(t1 - t0);
    }
    std::sort(times.begin(), times.end());
    double sum = 0.0;
    for (double v : times) {
        sum += v;
    }
    BenchResult out;
    out.shape = sc.name;
    out.op = sc.op;
    out.kernel = kernel;
    out.bytes_per_iter = static_cast<int>(total_bytes);
    out.runs = runs;
    out.mean_ms = sum / std::max(1, runs);
    out.p50_ms = times[static_cast<size_t>(runs / 2)];
    out.p95_ms = times[std::min(static_cast<size_t>(runs - 1), static_cast<size_t>(runs * 95 / 100))];
    out.gbps = (static_cast<double>(total_bytes) / 1.0e9) / (out.mean_ms / 1000.0);
    out.checksum = checksum_bytes(dst);
    return out;
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !value[0]) {
        return fallback;
    }
    return std::max(1, std::atoi(value));
}

void print_json(const std::vector<BenchResult>& rows, int warmup, int runs) {
    std::cout << "{\n";
    std::cout << "  \"has_neon\": " << (PHYT_HAS_NEON ? "true" : "false") << ",\n";
    std::cout << "  \"warmup\": " << warmup << ",\n";
    std::cout << "  \"runs\": " << runs << ",\n";
    std::cout << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const BenchResult& r = rows[i];
        std::cout << "    {"
                  << "\"shape\": \"" << r.shape << "\", "
                  << "\"op\": \"" << r.op << "\", "
                  << "\"kernel\": \"" << r.kernel << "\", "
                  << "\"bytes_per_iter\": " << r.bytes_per_iter << ", "
                  << "\"runs\": " << r.runs << ", "
                  << "\"mean_ms\": " << r.mean_ms << ", "
                  << "\"p50_ms\": " << r.p50_ms << ", "
                  << "\"p95_ms\": " << r.p95_ms << ", "
                  << "\"gbps\": " << r.gbps << ", "
                  << "\"checksum\": " << r.checksum
                  << "}";
        if (i + 1 != rows.size()) {
            std::cout << ",";
        }
        std::cout << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
}

} // namespace

int main() {
    const int warmup = env_int("LAYOUT_COPY_WARMUP", 20);
    const int runs = env_int("LAYOUT_COPY_RUNS", 200);
    const std::vector<ShapeCase> cases = {
        {"concat_160x160x2_pack8_inputs3", "concat", 160, 160, 2, 8, 3, 2},
        {"concat_80x80x16_pack8_inputs2", "concat", 80, 80, 16, 8, 2, 2},
        {"slice_160x160x4_pack8", "slice", 160, 160, 4, 8, 1, 2},
        {"slice_80x80x8_pack8", "slice", 80, 80, 8, 8, 1, 2},
        {"detect_slice_8400x18_pack8", "detect_tail", 8400, 18, 1, 8, 1, 2},
        {"detect_concat_6400x18_pack8_inputs3", "detect_tail", 6400, 18, 1, 8, 3, 2},
    };
    const std::vector<std::pair<std::string, CopyFn>> kernels = {
        {"memcpy", copy_memcpy},
        {"scalar64", copy_scalar64},
        {"neon128", copy_neon128},
        {"neon512", copy_neon512},
    };
    std::vector<BenchResult> rows;
    for (const ShapeCase& sc : cases) {
        for (const auto& kernel : kernels) {
            rows.push_back(run_case(sc, kernel.first, kernel.second, warmup, runs));
        }
    }
    print_json(rows, warmup, runs);
    return 0;
}

