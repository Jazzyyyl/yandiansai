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
    bool pack1_input;
};

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double min = 0.0;
    double max = 0.0;
};

struct Diff {
    double mean_abs = 0.0;
    double max_abs = 0.0;
    double cosine = 0.0;
    int compared = 0;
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

void fill_float(ncnn::Mat& mat, const std::vector<float>& values) {
    float* ptr = static_cast<float*>(mat);
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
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

int out_size(int input) {
    return (input - 3) / 2 + 1;
}

ncnn::Mat make_fp16_input(const Shape& s, std::vector<__fp16>& backing) {
    if (s.pack1_input) {
        backing.resize(static_cast<size_t>(s.w) * s.h * s.in_c);
        fill_fp16(backing.data(), backing.size(), 1.0f, 17);
        ncnn::Mat input(s.w, s.h, s.in_c, backing.data(), static_cast<size_t>(2u), 1);
        return input;
    }

    if (s.in_c % 8 != 0) {
        throw std::runtime_error("pack8 input channels must be divisible by 8");
    }
    backing.resize(static_cast<size_t>(s.w) * s.h * s.in_c);
    fill_fp16(backing.data(), backing.size(), 1.0f, 17);
    ncnn::Mat input(s.w, s.h, s.in_c / 8, backing.data(), static_cast<size_t>(16u), 8);
    return input;
}

std::vector<float> make_flat_weights(const Shape& s) {
    const size_t n = static_cast<size_t>(s.out_c) * s.in_c * 9;
    std::vector<float> weights(n);
    for (size_t i = 0; i < n; ++i) {
        weights[i] = pseudo_random(i + 101) * 0.035f;
    }
    return weights;
}

std::vector<__fp16> pack_weights_pack8(const Shape& s, const std::vector<float>& flat) {
    const int in_pack = s.in_c / 8;
    const int out_pack = s.out_c / 8;
    std::vector<__fp16> packed(static_cast<size_t>(out_pack) * in_pack * 9 * 8 * 8);
    for (int op = 0; op < out_pack; ++op) {
        for (int ip = 0; ip < in_pack; ++ip) {
            for (int k = 0; k < 9; ++k) {
                for (int ilane = 0; ilane < 8; ++ilane) {
                    __fp16* dst = packed.data() + (((static_cast<size_t>(op) * in_pack + ip) * 9 + k) * 8 + ilane) * 8;
                    const int ic = ip * 8 + ilane;
                    for (int olane = 0; olane < 8; ++olane) {
                        const int oc = op * 8 + olane;
                        dst[olane] = static_cast<__fp16>(flat[(static_cast<size_t>(oc) * s.in_c + ic) * 9 + k]);
                    }
                }
            }
        }
    }
    return packed;
}

std::vector<__fp16> pack_weights_pack1to8(const Shape& s, const std::vector<float>& flat) {
    const int out_pack = s.out_c / 8;
    std::vector<__fp16> packed(static_cast<size_t>(out_pack) * s.in_c * 9 * 8);
    for (int op = 0; op < out_pack; ++op) {
        for (int ic = 0; ic < s.in_c; ++ic) {
            for (int k = 0; k < 9; ++k) {
                __fp16* dst = packed.data() + ((static_cast<size_t>(op) * s.in_c + ic) * 9 + k) * 8;
                for (int olane = 0; olane < 8; ++olane) {
                    const int oc = op * 8 + olane;
                    dst[olane] = static_cast<__fp16>(flat[(static_cast<size_t>(oc) * s.in_c + ic) * 9 + k]);
                }
            }
        }
    }
    return packed;
}

ncnn::Layer* make_ncnn_conv3x3s2(const Shape& s, const ncnn::Option& opt, const std::vector<float>& flat_weights) {
    const int weight_size = s.out_c * s.in_c * 9;

    ncnn::Layer* op = ncnn::create_layer_cpu(ncnn::LayerType::Convolution);
    if (!op) {
        throw std::runtime_error("failed to create Convolution layer");
    }

    ncnn::ParamDict pd;
    pd.set(0, s.out_c);
    pd.set(1, 3);
    pd.set(11, 3);
    pd.set(2, 1);
    pd.set(12, 1);
    pd.set(3, 2);
    pd.set(13, 2);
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
    fill_float(weights[0], flat_weights);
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

void conv3x3s2_pack8_direct(const __fp16* input, const __fp16* weights, __fp16* output,
                            int w, int h, int in_c, int out_c, int threads) {
    const int ow = out_size(w);
    const int oh = out_size(h);
    const int in_pack = in_c / 8;
    const int out_pack = out_c / 8;
    const int in_pixels = w * h;
    const int out_pixels = ow * oh;

    #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int op = 0; op < out_pack; ++op) {
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox0 = 0; ox0 < ow; ox0 += 4) {
                const int remain = std::min(4, ow - ox0);
                float16x8_t acc0 = vdupq_n_f16(static_cast<__fp16>(0));
                float16x8_t acc1 = acc0;
                float16x8_t acc2 = acc0;
                float16x8_t acc3 = acc0;

                for (int ip = 0; ip < in_pack; ++ip) {
                    const __fp16* in_base = input + static_cast<size_t>(ip) * in_pixels * 8;
                    const __fp16* w_base = weights + static_cast<size_t>(op) * in_pack * 9 * 64 + static_cast<size_t>(ip) * 9 * 64;
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = oy * 2 + ky;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int k = ky * 3 + kx;
                            const int ix0 = ox0 * 2 + kx;
                            for (int ilane = 0; ilane < 8; ++ilane) {
                                const float16x8_t wv = vld1q_f16(w_base + (k * 8 + ilane) * 8);
                                const __fp16* p0 = in_base + (static_cast<size_t>(iy) * w + ix0) * 8 + ilane;
                                acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(p0[0]));
                                if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(p0[16]));
                                if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(p0[32]));
                                if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(p0[48]));
                            }
                        }
                    }
                }

                __fp16* out0 = output + (static_cast<size_t>(op) * out_pixels + oy * ow + ox0) * 8;
                vst1q_f16(out0, acc0);
                if (remain > 1) vst1q_f16(out0 + 8, acc1);
                if (remain > 2) vst1q_f16(out0 + 16, acc2);
                if (remain > 3) vst1q_f16(out0 + 24, acc3);
            }
        }
    }
}

void conv3x3s2_pack1to8_direct(const __fp16* input, const __fp16* weights, __fp16* output,
                               int w, int h, int in_c, int out_c, int threads) {
    const int ow = out_size(w);
    const int oh = out_size(h);
    const int out_pack = out_c / 8;
    const int in_pixels = w * h;
    const int out_pixels = ow * oh;

    #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int op = 0; op < out_pack; ++op) {
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox0 = 0; ox0 < ow; ox0 += 4) {
                const int remain = std::min(4, ow - ox0);
                float16x8_t acc0 = vdupq_n_f16(static_cast<__fp16>(0));
                float16x8_t acc1 = acc0;
                float16x8_t acc2 = acc0;
                float16x8_t acc3 = acc0;

                for (int ic = 0; ic < in_c; ++ic) {
                    const __fp16* in_base = input + static_cast<size_t>(ic) * in_pixels;
                    const __fp16* w_base = weights + (static_cast<size_t>(op) * in_c + ic) * 9 * 8;
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = oy * 2 + ky;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int k = ky * 3 + kx;
                            const int ix0 = ox0 * 2 + kx;
                            const float16x8_t wv = vld1q_f16(w_base + k * 8);
                            const __fp16* p0 = in_base + static_cast<size_t>(iy) * w + ix0;
                            acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(p0[0]));
                            if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(p0[2]));
                            if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(p0[4]));
                            if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(p0[6]));
                        }
                    }
                }

                __fp16* out0 = output + (static_cast<size_t>(op) * out_pixels + oy * ow + ox0) * 8;
                vst1q_f16(out0, acc0);
                if (remain > 1) vst1q_f16(out0 + 8, acc1);
                if (remain > 2) vst1q_f16(out0 + 16, acc2);
                if (remain > 3) vst1q_f16(out0 + 24, acc3);
            }
        }
    }
}

double run_ncnn_once(ncnn::Layer* layer, const ncnn::Mat& input, const ncnn::Option& opt, ncnn::Mat* output_out, float& checksum) {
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
    if (output_out) {
        *output_out = output;
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void run_custom_once(const Shape& s, const std::vector<__fp16>& input, const std::vector<__fp16>& packed_weights,
                     std::vector<__fp16>& output, int threads) {
    if (s.pack1_input) {
        conv3x3s2_pack1to8_direct(input.data(), packed_weights.data(), output.data(), s.w, s.h, s.in_c, s.out_c, threads);
    } else {
        conv3x3s2_pack8_direct(input.data(), packed_weights.data(), output.data(), s.w, s.h, s.in_c, s.out_c, threads);
    }
}

Stats bench_custom(const Shape& s, const std::vector<__fp16>& input, const std::vector<__fp16>& packed_weights,
                   int threads, int warmup, int runs, float& checksum) {
    const int ow = out_size(s.w);
    const int oh = out_size(s.h);
    std::vector<__fp16> output(static_cast<size_t>(ow) * oh * s.out_c);

    auto run_once = [&]() {
        const auto t0 = std::chrono::high_resolution_clock::now();
        run_custom_once(s, input, packed_weights, output, threads);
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

Stats bench_ncnn(const Shape& s, const ncnn::Mat& input, const std::vector<float>& flat_weights,
                 int threads, int warmup, int runs, float& checksum, ncnn::Mat* sample_output) {
    ncnn::Option opt;
    opt.num_threads = threads;
    opt.use_packing_layout = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_bf16_storage = false;
    opt.use_vulkan_compute = false;

    ncnn::Layer* layer = make_ncnn_conv3x3s2(s, opt, flat_weights);
    for (int i = 0; i < warmup; ++i) {
        run_ncnn_once(layer, input, opt, nullptr, checksum);
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_ncnn_once(layer, input, opt, i == 0 ? sample_output : nullptr, checksum));
    }
    layer->destroy_pipeline(opt);
    delete layer;
    return summarize(values);
}

Diff compare_outputs(const std::vector<__fp16>& custom, const ncnn::Mat& ncnn_output) {
    Diff d;
    if (ncnn_output.empty()) {
        return d;
    }
    const __fp16* ref = reinterpret_cast<const __fp16*>(static_cast<const void*>(ncnn_output));
    const size_t n = std::min(custom.size(), packed_elements(ncnn_output));
    double sum_abs = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(custom[i]);
        const double b = static_cast<double>(ref[i]);
        const double e = std::fabs(a - b);
        sum_abs += e;
        d.max_abs = std::max(d.max_abs, e);
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    d.compared = static_cast<int>(n);
    d.mean_abs = n > 0 ? sum_abs / n : 0.0;
    d.cosine = (norm_a > 0.0 && norm_b > 0.0) ? dot / std::sqrt(norm_a * norm_b) : 0.0;
    return d;
}

Diff numeric_diff(const Shape& s, const std::vector<__fp16>& input, const std::vector<__fp16>& packed_weights,
                  const ncnn::Mat& ncnn_output, int threads) {
    const int ow = out_size(s.w);
    const int oh = out_size(s.h);
    std::vector<__fp16> custom(static_cast<size_t>(ow) * oh * s.out_c);
    run_custom_once(s, input, packed_weights, custom, threads);
    return compare_outputs(custom, ncnn_output);
}

double gmacs(const Shape& s) {
    const int ow = out_size(s.w);
    const int oh = out_size(s.h);
    return static_cast<double>(ow) * oh * s.in_c * s.out_c * 9 / 1e9;
}

void print_stats_json(const Stats& s) {
    std::cout << "\"mean_ms\": " << s.mean
              << ", \"p50_ms\": " << s.p50
              << ", \"p95_ms\": " << s.p95
              << ", \"min_ms\": " << s.min
              << ", \"max_ms\": " << s.max;
}

void print_diff_json(const Diff& d) {
    std::cout << "\"mean_abs\": " << d.mean_abs
              << ", \"max_abs\": " << d.max_abs
              << ", \"cosine\": " << d.cosine
              << ", \"compared\": " << d.compared;
}

} // namespace

int main(int argc, char** argv) {
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int warmup = int_arg(argc, argv, "--warmup", 5);
    const int runs = int_arg(argc, argv, "--runs", 20);
    const std::string shape_filter = string_arg(argc, argv, "--shape", "");

    const std::vector<Shape> shapes = {
        {"direct_322x322_c16_to32_3x3s2_pack8", 322, 322, 16, 32, false},
        {"direct_162x162_c64_to64_3x3s2_pack8", 162, 162, 64, 64, false},
        {"direct_642x642_c3_to16_3x3s2_pack1to8", 642, 642, 3, 16, true},
        {"sgemm_82x82_c128_to128_3x3s2_pack8", 82, 82, 128, 128, false},
        {"sgemm_42x42_c128_to128_3x3s2_pack8", 42, 42, 128, 128, false},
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
        if (s.out_c % 8 != 0 || (!s.pack1_input && s.in_c % 8 != 0)) {
            continue;
        }

        std::vector<__fp16> input_backing;
        ncnn::Mat ncnn_input = make_fp16_input(s, input_backing);
        const std::vector<float> flat_weights = make_flat_weights(s);
        const std::vector<__fp16> packed_weights = s.pack1_input
            ? pack_weights_pack1to8(s, flat_weights)
            : pack_weights_pack8(s, flat_weights);

        ncnn::Mat sample_output;
        const Stats ncnn_stats = bench_ncnn(s, ncnn_input, flat_weights, threads, warmup, runs, checksum, &sample_output);
        const Diff diff = numeric_diff(s, input_backing, packed_weights, sample_output, threads);
        const Stats custom_stats = bench_custom(s, input_backing, packed_weights, threads, warmup, runs, checksum);
        const double speedup = custom_stats.mean > 0.0 ? ncnn_stats.mean / custom_stats.mean : 0.0;

        if (!first) {
            std::cout << ",\n";
        }
        first = false;
        std::cout << "    {\n";
        std::cout << "      \"name\": \"" << s.name << "\",\n";
        std::cout << "      \"w\": " << s.w << ", \"h\": " << s.h << ", \"out_w\": " << out_size(s.w)
                  << ", \"out_h\": " << out_size(s.h) << ", \"in_c\": " << s.in_c << ", \"out_c\": " << s.out_c
                  << ", \"pack1_input\": " << (s.pack1_input ? "true" : "false") << ",\n";
        std::cout << "      \"gmacs\": " << gmacs(s) << ",\n";
        std::cout << "      \"ncnn_layer\": {";
        print_stats_json(ncnn_stats);
        std::cout << "},\n";
        std::cout << "      \"custom_direct\": {";
        print_stats_json(custom_stats);
        std::cout << "},\n";
        std::cout << "      \"diff_vs_ncnn\": {";
        print_diff_json(diff);
        std::cout << "},\n";
        std::cout << "      \"speedup_custom_vs_ncnn\": " << speedup << "\n";
        std::cout << "    }";
    }
    std::cout << "\n  ],\n";
    std::cout << "  \"checksum\": " << checksum << "\n";
    std::cout << "}\n";
    return 0;
}

