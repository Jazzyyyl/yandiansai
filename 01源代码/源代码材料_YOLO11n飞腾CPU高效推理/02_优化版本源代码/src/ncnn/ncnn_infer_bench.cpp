#include "net.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static const char* value_after(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

static int int_after(int argc, char** argv, const char* key, int fallback) {
    return std::atoi(value_after(argc, argv, key, std::to_string(fallback).c_str()));
}

template <typename T>
static bool read_value(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(f);
}

static std::vector<ncnn::Mat> read_input_tensors(const char* path, int expected_size) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("failed to open input tensor file: ") + path);
    }
    uint32_t magic = 0;
    uint32_t count = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t c = 0;
    if (!read_value(f, magic) || !read_value(f, count) || !read_value(f, w) || !read_value(f, h) || !read_value(f, c) ||
        magic != 0x4E54454Eu) {
        throw std::runtime_error("invalid input tensor file");
    }
    if (w != static_cast<uint32_t>(expected_size) || h != static_cast<uint32_t>(expected_size) || c != 3u) {
        throw std::runtime_error("input tensor shape mismatch");
    }
    const size_t values = static_cast<size_t>(w) * h * c;
    std::vector<ncnn::Mat> tensors;
    tensors.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ncnn::Mat mat(static_cast<int>(w), static_cast<int>(h), static_cast<int>(c));
        f.read(reinterpret_cast<char*>(static_cast<float*>(mat)), static_cast<std::streamsize>(values * sizeof(float)));
        if (!f) {
            throw std::runtime_error("truncated input tensor file");
        }
        tensors.push_back(mat);
    }
    return tensors;
}

static std::vector<double> summarize(const std::vector<double>& values) {
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double v : sorted) {
        sum += v;
    }
    auto pct = [&](double p) {
        if (sorted.empty()) {
            return 0.0;
        }
        const double pos = (sorted.size() - 1) * p;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, sorted.size() - 1);
        const double frac = pos - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };
    return {
        sorted.empty() ? 0.0 : sum / sorted.size(),
        pct(0.50),
        pct(0.95),
        sorted.empty() ? 0.0 : sorted.front(),
        sorted.empty() ? 0.0 : sorted.back(),
    };
}

int main(int argc, char** argv) {
    const char* param_path = value_after(argc, argv, "--param", "");
    const char* bin_path = value_after(argc, argv, "--bin", "");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int warmup = int_after(argc, argv, "--warmup", 3);
    const int runs = int_after(argc, argv, "--runs", 20);
    const int packing = int_after(argc, argv, "--packing", 0);
    const int winograd = int_after(argc, argv, "--winograd", -1);
    const int sgemm = int_after(argc, argv, "--sgemm", -1);
    const int bf16_storage = int_after(argc, argv, "--bf16-storage", -1);
    const int fp16_packed = int_after(argc, argv, "--fp16-packed", -1);
    const int fp16_storage = int_after(argc, argv, "--fp16-storage", -1);
    const int fp16_arithmetic = int_after(argc, argv, "--fp16-arithmetic", -1);
    const char* input_bin = value_after(argc, argv, "--input-bin", "");

    if (std::strlen(param_path) == 0 || std::strlen(bin_path) == 0) {
        std::cerr << "Usage: ncnn_infer_bench --param model.param --bin model.bin "
                  << "[--input-size 640 --threads 8 --warmup 3 --runs 20 --packing 0|1 "
                  << "--winograd -1|0|1 --sgemm -1|0|1 --bf16-storage -1|0|1 "
                  << "--fp16-packed -1|0|1 --fp16-storage -1|0|1 "
                  << "--fp16-arithmetic -1|0|1 --input-bin tensors.bin]\n";
        return 2;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    if (winograd >= 0) {
        net.opt.use_winograd_convolution = winograd != 0;
        net.opt.use_winograd23_convolution = winograd != 0;
        net.opt.use_winograd43_convolution = winograd != 0;
        net.opt.use_winograd63_convolution = winograd != 0;
    }
    if (sgemm >= 0) {
        net.opt.use_sgemm_convolution = sgemm != 0;
    }
    if (bf16_storage >= 0) {
        net.opt.use_bf16_storage = bf16_storage != 0;
    }
    if (fp16_packed >= 0) {
        net.opt.use_fp16_packed = fp16_packed != 0;
    }
    if (fp16_storage >= 0) {
        net.opt.use_fp16_storage = fp16_storage != 0;
    }
    if (fp16_arithmetic >= 0) {
        net.opt.use_fp16_arithmetic = fp16_arithmetic != 0;
    }

    if (net.load_param(param_path) != 0) {
        std::cerr << "failed to load param: " << param_path << "\n";
        return 3;
    }
    if (net.load_model(bin_path) != 0) {
        std::cerr << "failed to load bin: " << bin_path << "\n";
        return 4;
    }

    const std::vector<const char*>& input_names = net.input_names();
    const std::vector<const char*>& output_names = net.output_names();
    if (input_names.empty() || output_names.empty()) {
        std::cerr << "model has empty input/output names\n";
        return 5;
    }

    std::vector<ncnn::Mat> inputs;
    if (std::strlen(input_bin) > 0) {
        try {
            inputs = read_input_tensors(input_bin, input_size);
        } catch (const std::exception& exc) {
            std::cerr << exc.what() << "\n";
            return 7;
        }
    } else {
        ncnn::Mat input(input_size, input_size, 3);
        input.fill(0.01f);
        inputs.push_back(input);
    }
    if (inputs.empty()) {
        std::cerr << "no input tensors\n";
        return 8;
    }
    ncnn::Mat output;

    for (int i = 0; i < warmup; ++i) {
        ncnn::Extractor ex = net.create_extractor();
        ex.input(input_names[0], inputs[0]);
        ex.extract(output_names[0], output);
    }

    std::vector<double> values;
    values.reserve(static_cast<size_t>(runs) * inputs.size());
    for (int i = 0; i < runs; ++i) {
        for (const ncnn::Mat& input : inputs) {
            ncnn::Extractor ex = net.create_extractor();
            auto t0 = std::chrono::high_resolution_clock::now();
            ex.input(input_names[0], input);
            const int ret = ex.extract(output_names[0], output);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (ret != 0) {
                std::cerr << "extract failed: " << ret << "\n";
                return 6;
            }
            values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    const std::vector<double> s = summarize(values);
    auto option_json = [](int value) -> std::string {
        if (value < 0) {
            return "\"default\"";
        }
        return value != 0 ? "true" : "false";
    };

    std::cout << "{\n"
              << "  \"param\": \"" << param_path << "\",\n"
              << "  \"bin\": \"" << bin_path << "\",\n"
              << "  \"input\": \"" << input_names[0] << "\",\n"
              << "  \"output\": \"" << output_names[0] << "\",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"input_bin\": \"" << input_bin << "\",\n"
              << "  \"input_samples\": " << inputs.size() << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
              << "  \"winograd\": " << option_json(winograd) << ",\n"
              << "  \"sgemm\": " << option_json(sgemm) << ",\n"
              << "  \"bf16_storage\": " << option_json(bf16_storage) << ",\n"
              << "  \"fp16_packed\": " << option_json(fp16_packed) << ",\n"
              << "  \"fp16_storage\": " << option_json(fp16_storage) << ",\n"
              << "  \"fp16_arithmetic\": " << option_json(fp16_arithmetic) << ",\n"
              << "  \"warmup\": " << warmup << ",\n"
              << "  \"runs\": " << runs << ",\n"
              << "  \"mean_ms\": " << s[0] << ",\n"
              << "  \"p50_ms\": " << s[1] << ",\n"
              << "  \"p95_ms\": " << s[2] << ",\n"
              << "  \"min_ms\": " << s[3] << ",\n"
              << "  \"max_ms\": " << s[4] << ",\n"
              << "  \"fps_mean\": " << (s[0] > 0.0 ? 1000.0 / s[0] : 0.0) << ",\n"
              << "  \"output_shape\": [" << output.w << ", " << output.h << ", " << output.c << ", " << output.dims << "]\n"
              << "}\n";
    return 0;
}

