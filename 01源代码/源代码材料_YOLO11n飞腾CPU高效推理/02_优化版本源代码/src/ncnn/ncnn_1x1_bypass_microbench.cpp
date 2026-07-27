#include "layer.h"
#include "layer_type.h"
#include "mat.h"
#include "modelbin.h"
#include "option.h"
#include "paramdict.h"

#include <arm_neon.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Shape {
    const char* name;
    int w;
    int h;
    int in_c;
    int out_c;
};

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double min = 0.0;
    double max = 0.0;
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

void fill_float(ncnn::Mat& mat, float scale, size_t seed) {
    float* ptr = static_cast<float*>(mat);
    const size_t n = mat.total();
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = pseudo_random(i + seed) * scale;
    }
}

void fill_float_constant(ncnn::Mat& mat, float value) {
    float* ptr = static_cast<float*>(mat);
    const size_t n = mat.total();
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = value;
    }
}

size_t packed_elements(const ncnn::Mat& mat) {
    return static_cast<size_t>(mat.w) * mat.h * mat.c * mat.elempack;
}

ncnn::Mat make_fp16_pack8_input(const Shape& s) {
    if (s.in_c % 8 != 0) {
        throw std::runtime_error("input channels must be divisible by 8");
    }
    ncnn::Mat input(s.w, s.h, s.in_c / 8, static_cast<size_t>(16u), 8);
    fill_fp16(reinterpret_cast<__fp16*>(static_cast<void*>(input)), packed_elements(input), 1.0f, 17);
    return input;
}

ncnn::Layer* make_ncnn_conv1x1(const Shape& s, const ncnn::Option& opt) {
    const int weight_size = s.out_c * s.in_c;

    ncnn::Layer* op = ncnn::create_layer_cpu(ncnn::LayerType::Convolution);
    if (!op) {
        throw std::runtime_error("failed to create Convolution layer");
    }

    ncnn::ParamDict pd;
    pd.set(0, s.out_c);
    pd.set(1, 1);
    pd.set(11, 1);
    pd.set(2, 1);
    pd.set(12, 1);
    pd.set(3, 1);
    pd.set(13, 1);
    pd.set(4, 0);
    pd.set(14, 0);
    pd.set(15, 0);
    pd.set(16, 0);
    pd.set(5, 1);
    pd.set(6, weight_size);
    pd.set(8, 0);
    if (op->load_param(pd) != 0) {
        delete op;
        throw std::runtime_error("Convolution load_param failed");
    }

    ncnn::Mat weights[2];
    weights[0] = ncnn::Mat(weight_size);
    weights[1] = ncnn::Mat(s.out_c);
    fill_float(weights[0], 0.08f, 101);
    fill_float_constant(weights[1], 0.0f);

    if (op->load_model(ncnn::ModelBinFromMatArray(weights)) != 0) {
        delete op;
        throw std::runtime_error("Convolution load_model failed");
    }
    if (op->create_pipeline(opt) != 0) {
        delete op;
        throw std::runtime_error("Convolution create_pipeline failed");
    }
    return op;
}

double run_ncnn_once(ncnn::Layer* layer, const ncnn::Mat& input, const ncnn::Option& opt, float& checksum) {
    ncnn::Mat output;
    const auto t0 = std::chrono::high_resolution_clock::now();
    const int ret = layer->forward(input, output, opt);
    const auto t1 = std::chrono::high_resolution_clock::now();
    if (ret != 0 || output.empty()) {
        throw std::runtime_error("Convolution forward failed");
    }
    const __fp16* ptr = reinterpret_cast<const __fp16*>(static_cast<const void*>(output));
    const size_t n = packed_elements(output);
    const size_t step = std::max<size_t>(1, n / 1024);
    float sum = 0.0f;
    for (size_t i = 0; i < n; i += step) {
        sum += static_cast<float>(ptr[i]);
    }
    checksum += sum * 1e-7f;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Prototype fused 1x1 pack8 kernel: read packed input directly and avoid writing a BT tile.
// It is intentionally narrow: fp16 arithmetic, pack8 input/output, channel counts divisible by 8.
void conv1x1_pack8_direct_n4(const __fp16* input, const __fp16* weights, const __fp16* bias, __fp16* output,
                             int pixels, int in_c, int out_c, int threads) {
    const int in_pack = in_c / 8;
    const int out_pack = out_c / 8;
    const int blocks = (pixels + 3) / 4;

    #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int op = 0; op < out_pack; ++op) {
        for (int b = 0; b < blocks; ++b) {
            const int n0 = b * 4;
            const int remain = std::min(4, pixels - n0);
            float16x8_t acc0 = vld1q_f16(bias + op * 8);
            float16x8_t acc1 = acc0;
            float16x8_t acc2 = acc0;
            float16x8_t acc3 = acc0;

            for (int ip = 0; ip < in_pack; ++ip) {
                const __fp16* in0 = input + (static_cast<size_t>(ip) * pixels + n0) * 8;
                const __fp16* wbase = weights + (static_cast<size_t>(op) * in_c + ip * 8) * 8;
                for (int lane = 0; lane < 8; ++lane) {
                    const float16x8_t wv = vld1q_f16(wbase + lane * 8);
                    acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(in0[lane]));
                    if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(in0[8 + lane]));
                    if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(in0[16 + lane]));
                    if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(in0[24 + lane]));
                }
            }

            __fp16* out0 = output + (static_cast<size_t>(op) * pixels + n0) * 8;
            vst1q_f16(out0, acc0);
            if (remain > 1) vst1q_f16(out0 + 8, acc1);
            if (remain > 2) vst1q_f16(out0 + 16, acc2);
            if (remain > 3) vst1q_f16(out0 + 24, acc3);
        }
    }
}

Stats bench_custom(const Shape& s, int threads, int warmup, int runs, float& checksum) {
    const int pixels = s.w * s.h;
    const size_t input_n = static_cast<size_t>(pixels) * s.in_c;
    const size_t output_n = static_cast<size_t>(pixels) * s.out_c;
    const size_t weight_n = static_cast<size_t>(s.out_c / 8) * s.in_c * 8;

    std::vector<__fp16> input(input_n);
    std::vector<__fp16> output(output_n);
    std::vector<__fp16> weights(weight_n);
    std::vector<__fp16> bias(s.out_c);
    fill_fp16(input.data(), input.size(), 1.0f, 17);
    fill_fp16(weights.data(), weights.size(), 0.08f, 101);
    fill_fp16(bias.data(), bias.size(), 0.0f, 0);

    auto run_once = [&]() {
        const auto t0 = std::chrono::high_resolution_clock::now();
        conv1x1_pack8_direct_n4(input.data(), weights.data(), bias.data(), output.data(), pixels, s.in_c, s.out_c, threads);
        const auto t1 = std::chrono::high_resolution_clock::now();
        float sum = 0.0f;
        const size_t step = std::max<size_t>(1, output.size() / 1024);
        for (size_t i = 0; i < output.size(); i += step) {
            sum += static_cast<float>(output[i]);
        }
        checksum += sum * 1e-7f;
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (int i = 0; i < warmup; ++i) {
        run_once();
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_once());
    }
    return summarize(values);
}

Stats bench_ncnn(const Shape& s, int threads, int warmup, int runs, float& checksum) {
    ncnn::Option opt;
    opt.num_threads = threads;
    opt.use_packing_layout = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_bf16_storage = false;
    opt.use_vulkan_compute = false;

    ncnn::Mat input = make_fp16_pack8_input(s);
    ncnn::Layer* layer = make_ncnn_conv1x1(s, opt);
    for (int i = 0; i < warmup; ++i) {
        run_ncnn_once(layer, input, opt, checksum);
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_ncnn_once(layer, input, opt, checksum));
    }
    layer->destroy_pipeline(opt);
    delete layer;
    return summarize(values);
}

double gmacs(const Shape& s) {
    return static_cast<double>(s.w) * s.h * s.in_c * s.out_c / 1e9;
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
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int warmup = int_arg(argc, argv, "--warmup", 5);
    const int runs = int_arg(argc, argv, "--runs", 30);
    const std::string shape_filter = string_arg(argc, argv, "--shape", "");

    const std::vector<Shape> shapes = {
        {"sgemm_80x80_c256_to64_1x1", 80, 80, 256, 64},
        {"sgemm_160x160_c48_to64_1x1", 160, 160, 48, 64},
        {"sgemm_40x40_c192_to128_1x1", 40, 40, 192, 128},
        {"sgemm_80x80_c80_to80_1x1", 80, 80, 80, 80},
        {"sgemm_80x80_c64_to64_1x1", 80, 80, 64, 64},
        {"sgemm_160x160_c32_to32_1x1", 160, 160, 32, 32},
        {"sgemm_80x80_c96_to128_1x1", 80, 80, 96, 128},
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
        if (s.in_c % 8 != 0 || s.out_c % 8 != 0) {
            continue;
        }
        const Stats custom = bench_custom(s, threads, warmup, runs, checksum);
        const Stats ncnn = bench_ncnn(s, threads, warmup, runs, checksum);
        const double speedup = ncnn.mean > 0.0 ? ncnn.mean / custom.mean : 0.0;
        if (!first) {
            std::cout << ",\n";
        }
        first = false;
        std::cout << "    {\n";
        std::cout << "      \"name\": \"" << s.name << "\",\n";
        std::cout << "      \"w\": " << s.w << ", \"h\": " << s.h << ", \"in_c\": " << s.in_c << ", \"out_c\": " << s.out_c << ",\n";
        std::cout << "      \"gmacs\": " << gmacs(s) << ",\n";
        std::cout << "      \"custom_direct\": {";
        print_stats_json(custom);
        std::cout << "},\n";
        std::cout << "      \"ncnn_layer\": {";
        print_stats_json(ncnn);
        std::cout << "},\n";
        std::cout << "      \"speedup_custom_vs_ncnn\": " << speedup << "\n";
        std::cout << "    }";
    }
    std::cout << "\n  ],\n";
    std::cout << "  \"checksum\": " << checksum << "\n";
    std::cout << "}\n";
    return 0;
}

