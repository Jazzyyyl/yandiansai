#include "layer.h"
#include "layer_type.h"
#include "mat.h"
#include "modelbin.h"
#include "option.h"
#include "paramdict.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Shape {
    const char* name;
    int in_w;
    int in_h;
    int in_c;
    int out_c;
    int kernel;
    int stride;
    int pad;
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

double double_arg(int argc, char** argv, const char* key, double fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return std::strtod(argv[i + 1], nullptr);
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
    return (static_cast<int>(x & 2047u) - 1024) / 1024.0f;
}

void fill_random(ncnn::Mat& mat, float scale) {
    float* ptr = static_cast<float*>(mat);
    const size_t n = mat.total();
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = pseudo_random(i) * scale;
    }
}

void fill_constant(ncnn::Mat& mat, float value) {
    float* ptr = static_cast<float*>(mat);
    const size_t n = mat.total();
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = value;
    }
}

void fill_random_int8(ncnn::Mat& mat) {
    signed char* ptr = static_cast<signed char*>(mat);
    const size_t n = mat.total();
    for (size_t i = 0; i < n; ++i) {
        const int v = static_cast<int>(pseudo_random(i) * 63.0f);
        ptr[i] = static_cast<signed char>(std::max(-127, std::min(127, v)));
    }
}

ncnn::Mat make_input(const Shape& shape) {
    ncnn::Mat input(shape.in_w, shape.in_h, shape.in_c);
    fill_random(input, 1.0f);
    return input;
}

ncnn::Layer* make_conv_layer(const Shape& shape, bool int8, const ncnn::Option& opt) {
    const int weight_size = shape.out_c * shape.in_c * shape.kernel * shape.kernel;

    ncnn::Layer* op = ncnn::create_layer_cpu(ncnn::LayerType::Convolution);
    if (!op) {
        throw std::runtime_error("failed to create Convolution layer");
    }

    ncnn::ParamDict pd;
    pd.set(0, shape.out_c);
    pd.set(1, shape.kernel);
    pd.set(11, shape.kernel);
    pd.set(2, 1);
    pd.set(12, 1);
    pd.set(3, shape.stride);
    pd.set(13, shape.stride);
    pd.set(4, shape.pad);
    pd.set(14, shape.pad);
    pd.set(15, shape.pad);
    pd.set(16, shape.pad);
    pd.set(5, 1);
    pd.set(6, weight_size);
    pd.set(8, int8 ? 2 : 0);
    if (op->load_param(pd) != 0) {
        delete op;
        throw std::runtime_error("Convolution load_param failed");
    }

    ncnn::Mat weights[4];
    weights[1] = ncnn::Mat(shape.out_c);
    fill_random(weights[1], 0.02f);
    if (int8) {
        weights[0] = ncnn::Mat(weight_size, (size_t)1u, 1);
        fill_random_int8(weights[0]);
        weights[2] = ncnn::Mat(shape.out_c);
        weights[3] = ncnn::Mat(1);
        fill_constant(weights[2], 127.0f);
        fill_constant(weights[3], 127.0f);
    } else {
        weights[0] = ncnn::Mat(weight_size);
        fill_random(weights[0], 0.08f);
    }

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

double run_once(ncnn::Layer* layer, const ncnn::Mat& input, const ncnn::Option& opt, float& checksum) {
    ncnn::Mat output;
    const auto t0 = std::chrono::high_resolution_clock::now();
    const int ret = layer->forward(input, output, opt);
    const auto t1 = std::chrono::high_resolution_clock::now();
    if (ret != 0 || output.empty()) {
        throw std::runtime_error("Convolution forward failed");
    }
    const float* ptr = static_cast<const float*>(output);
    const size_t n = output.total();
    float sum = 0.0f;
    const size_t step = std::max<size_t>(1, n / 1024);
    for (size_t i = 0; i < n; i += step) {
        sum += ptr[i];
    }
    volatile float guard = sum;
    (void)guard;
    checksum += 1e-6f;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

Stats bench_layer(const Shape& shape, bool int8, int pack, int threads, int warmup, int runs, float& checksum) {
    ncnn::Option opt;
    opt.num_threads = threads;
    opt.use_packing_layout = pack > 1;
    opt.use_int8_inference = int8;
    opt.use_vulkan_compute = false;

    ncnn::Mat input = make_input(shape);
    ncnn::Layer* layer = make_conv_layer(shape, int8, opt);
    for (int i = 0; i < warmup; ++i) {
        run_once(layer, input, opt, checksum);
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        values.push_back(run_once(layer, input, opt, checksum));
    }
    layer->destroy_pipeline(opt);
    delete layer;
    return summarize(values);
}

double gmacs(const Shape& s) {
    const int out_w = (s.in_w + 2 * s.pad - s.kernel) / s.stride + 1;
    const int out_h = (s.in_h + 2 * s.pad - s.kernel) / s.stride + 1;
    return static_cast<double>(out_w) * out_h * s.out_c * s.in_c * s.kernel * s.kernel / 1e9;
}

double json_number(double value) {
    return std::isfinite(value) ? value : 0.0;
}

} // namespace

int main(int argc, char** argv) {
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int warmup = int_arg(argc, argv, "--warmup", 3);
    const int runs = int_arg(argc, argv, "--runs", 20);
    const int int8_float = int_arg(argc, argv, "--int8-float", 1);
    const int direct_int8 = int_arg(argc, argv, "--direct-int8", 1);
    const double gate = double_arg(argc, argv, "--gate", 1.15);
    const std::string shape_filter = string_arg(argc, argv, "--shape", "");
    const int pack_filter = int_arg(argc, argv, "--pack", 0);

    const std::vector<Shape> shapes = {
        {"conv_9", 160, 160, 64, 64, 3, 2, 1},
        {"conv_14", 80, 80, 128, 128, 3, 2, 1},
        {"conv_4", 320, 320, 16, 32, 3, 2, 1},
        {"conv_24", 40, 40, 128, 256, 3, 2, 1},
        {"conv_8", 160, 160, 48, 64, 1, 1, 0},
        {"conv_13", 80, 80, 96, 128, 1, 1, 0},
    };
    const std::vector<int> packs = {1, 4};

    float checksum = 0.0f;
    int pack4_pass_float_input = 0;
    int pack4_pass_int8_input = 0;

    std::cout << "{\n";
    std::cout << "  \"threads\": " << threads << ",\n";
    std::cout << "  \"warmup\": " << warmup << ",\n";
    std::cout << "  \"runs\": " << runs << ",\n";
    std::cout << "  \"int8_float_enabled\": " << (int8_float ? "true" : "false") << ",\n";
    std::cout << "  \"direct_int8_enabled\": " << (direct_int8 ? "true" : "false") << ",\n";
    std::cout << "  \"gate\": " << gate << ",\n";
    std::cout << "  \"shape_filter\": \"" << shape_filter << "\",\n";
    std::cout << "  \"pack_filter\": " << pack_filter << ",\n";
    std::cout << "  \"rows\": [\n";
    bool first = true;
    try {
        for (const Shape& shape : shapes) {
            if (!shape_filter.empty() && shape_filter != shape.name) {
                continue;
            }
            for (int pack : packs) {
                if (pack_filter != 0 && pack_filter != pack) {
                    continue;
                }
                if (pack > 1 && shape.in_c % pack != 0) {
                    continue;
                }
                std::cerr << "bench " << shape.name << " pack" << pack << " fp32\n";
                const Stats fp32 = bench_layer(shape, false, pack, threads, warmup, runs, checksum);
                Stats int8_float_input;
                if (int8_float) {
                    std::cerr << "bench " << shape.name << " pack" << pack << " int8_float_input\n";
                    int8_float_input = bench_layer(shape, true, pack, threads, warmup, runs, checksum);
                }

                Stats int8_direct;
                if (direct_int8) {
                    std::cerr << "bench " << shape.name << " pack" << pack << " int8_direct_input\n";
                    ncnn::Option opt_q;
                    opt_q.num_threads = threads;
                    opt_q.use_packing_layout = pack > 1;
                    ncnn::Mat input = make_input(shape);
                    ncnn::Mat scale(1);
                    scale[0] = 127.0f;
                    ncnn::Mat input_int8;
                    ncnn::quantize_to_int8(input, input_int8, scale, opt_q);
                    opt_q.use_int8_inference = true;
                    ncnn::Layer* int8_layer = make_conv_layer(shape, true, opt_q);
                    for (int i = 0; i < warmup; ++i) {
                        run_once(int8_layer, input_int8, opt_q, checksum);
                    }
                    std::vector<double> int8_direct_values;
                    for (int i = 0; i < runs; ++i) {
                        int8_direct_values.push_back(run_once(int8_layer, input_int8, opt_q, checksum));
                    }
                    int8_layer->destroy_pipeline(opt_q);
                    delete int8_layer;
                    int8_direct = summarize(int8_direct_values);
                }

                const double speedup_float = int8_float_input.mean > 0.0 ? fp32.mean / int8_float_input.mean : 0.0;
                const double speedup_direct = int8_direct.mean > 0.0 ? fp32.mean / int8_direct.mean : 0.0;
                if (pack == 4 && speedup_float >= gate) {
                    pack4_pass_float_input++;
                }
                if (pack == 4 && speedup_direct >= gate) {
                    pack4_pass_int8_input++;
                }

                if (!first) {
                    std::cout << ",\n";
                }
                first = false;
                std::cout << "    {"
                          << "\"shape\": \"" << shape.name << "\", "
                          << "\"in_w\": " << shape.in_w << ", "
                          << "\"in_h\": " << shape.in_h << ", "
                          << "\"in_c\": " << shape.in_c << ", "
                          << "\"out_c\": " << shape.out_c << ", "
                          << "\"kernel\": " << shape.kernel << ", "
                          << "\"stride\": " << shape.stride << ", "
                          << "\"pad\": " << shape.pad << ", "
                          << "\"pack\": " << pack << ", "
                          << "\"packing_layout\": " << (pack > 1 ? "true" : "false") << ", "
                          << "\"input_pack\": 1, "
                          << "\"gmacs\": " << json_number(gmacs(shape)) << ", "
                          << "\"fp32_ms\": " << json_number(fp32.mean) << ", "
                          << "\"int8_float_input_ms\": " << json_number(int8_float_input.mean) << ", "
                          << "\"int8_direct_input_ms\": " << json_number(int8_direct.mean) << ", "
                          << "\"speedup_int8_float_input\": " << json_number(speedup_float) << ", "
                          << "\"speedup_int8_direct_input\": " << json_number(speedup_direct) << ", "
                          << "\"fp32_p95_ms\": " << json_number(fp32.p95) << ", "
                          << "\"int8_float_input_p95_ms\": " << json_number(int8_float_input.p95) << ", "
                          << "\"int8_direct_input_p95_ms\": " << json_number(int8_direct.p95) << "}";
            }
        }
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
    const bool pass = pack4_pass_float_input >= 2 || pack4_pass_int8_input >= 2;
    std::cout << "\n  ],\n";
    std::cout << "  \"pack4_pass_float_input_count\": " << pack4_pass_float_input << ",\n";
    std::cout << "  \"pack4_pass_int8_direct_count\": " << pack4_pass_int8_input << ",\n";
    std::cout << "  \"decision\": \"" << (pass ? "continue_mixed_precision_search" : "reject_mixed_precision_before_accuracy") << "\",\n";
    std::cout << "  \"checksum\": " << json_number(checksum) << "\n";
    std::cout << "}\n";
    return 0;
}

