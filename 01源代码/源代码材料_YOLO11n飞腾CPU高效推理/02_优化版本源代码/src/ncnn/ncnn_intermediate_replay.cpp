#include "net.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
    size_t count = 0;
};

const char* value_after(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int int_after(int argc, char** argv, const char* key, int fallback) {
    return std::atoi(value_after(argc, argv, key, std::to_string(fallback).c_str()));
}

template <typename T>
bool read_value(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(f);
}

std::vector<ncnn::Mat> read_input_tensors(const char* path, int expected_size) {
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

size_t scalar_count(const ncnn::Mat& mat) {
    return mat.total() * static_cast<size_t>(mat.elempack);
}

std::vector<float> flatten_mat(const ncnn::Mat& mat) {
    const size_t n = scalar_count(mat);
    std::vector<float> out(n);
    if (n == 0) {
        return out;
    }
    const size_t scalar_size = mat.elempack > 0 ? mat.elemsize / static_cast<size_t>(mat.elempack) : mat.elemsize;
    if (scalar_size == sizeof(float)) {
        const float* ptr = reinterpret_cast<const float*>(static_cast<const void*>(mat));
        for (size_t i = 0; i < n; ++i) {
            out[i] = ptr[i];
        }
    } else if (scalar_size == sizeof(__fp16)) {
        const __fp16* ptr = reinterpret_cast<const __fp16*>(static_cast<const void*>(mat));
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<float>(ptr[i]);
        }
    } else {
        throw std::runtime_error("unsupported mat scalar size");
    }
    return out;
}

Diff compare_mat(const ncnn::Mat& a, const ncnn::Mat& b) {
    const std::vector<float> av = flatten_mat(a);
    const std::vector<float> bv = flatten_mat(b);
    Diff d;
    d.count = std::min(av.size(), bv.size());
    if (av.size() != bv.size() || d.count == 0) {
        d.mean_abs = std::numeric_limits<double>::infinity();
        d.max_abs = std::numeric_limits<double>::infinity();
        d.cosine = 0.0;
        return d;
    }
    double sum_abs = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < d.count; ++i) {
        const double x = av[i];
        const double y = bv[i];
        const double e = std::fabs(x - y);
        sum_abs += e;
        d.max_abs = std::max(d.max_abs, e);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    d.mean_abs = sum_abs / d.count;
    d.cosine = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    return d;
}

int extract_full(ncnn::Net& net, const char* input_name, const char* output_name, const ncnn::Mat& input, ncnn::Mat& output) {
    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input(input_name, input);
    if (ret != 0) {
        return ret;
    }
    return ex.extract(output_name, output);
}

int extract_head(ncnn::Net& net, const char* input_name, const char* tap_blob, const ncnn::Mat& input, ncnn::Mat& tap) {
    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input(input_name, input);
    if (ret != 0) {
        return ret;
    }
    return ex.extract(tap_blob, tap);
}

int extract_tail_replay(ncnn::Net& net, const char* tap_blob, const char* output_name, const ncnn::Mat& tap, ncnn::Mat& output) {
    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input(tap_blob, tap);
    if (ret != 0) {
        return ret;
    }
    return ex.extract(output_name, output);
}

void print_stats_json(const char* name, const Stats& s, bool comma) {
    std::cout << "  \"" << name << "\": {"
              << "\"mean_ms\": " << s.mean
              << ", \"p50_ms\": " << s.p50
              << ", \"p95_ms\": " << s.p95
              << ", \"min_ms\": " << s.min
              << ", \"max_ms\": " << s.max
              << "}" << (comma ? "," : "") << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const char* param_path = value_after(argc, argv, "--param", "");
    const char* bin_path = value_after(argc, argv, "--bin", "");
    const char* tail_param_path = value_after(argc, argv, "--tail-param", "");
    const char* tail_bin_path = value_after(argc, argv, "--tail-bin", "");
    const char* tail_input_name_arg = value_after(argc, argv, "--tail-input", "tail_in");
    const char* input_bin = value_after(argc, argv, "--input-bin", "");
    const char* tap_blob = value_after(argc, argv, "--tap-blob", "1");
    const char* output_arg = value_after(argc, argv, "--output", "");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int warmup = int_after(argc, argv, "--warmup", 3);
    const int runs = int_after(argc, argv, "--runs", 10);
    const int packing = int_after(argc, argv, "--packing", 1);

    if (std::strlen(param_path) == 0 || std::strlen(bin_path) == 0) {
        std::cerr << "Usage: ncnn_intermediate_replay --param model.param --bin model.bin "
                  << "[--input-bin tensors.bin --tap-blob 1 --output out0 --input-size 640 "
                  << "--threads 8 --warmup 3 --runs 10 --packing 0|1]\n";
        return 2;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    if (net.load_param(param_path) != 0) {
        std::cerr << "failed to load param: " << param_path << "\n";
        return 3;
    }
    if (net.load_model(bin_path) != 0) {
        std::cerr << "failed to load bin: " << bin_path << "\n";
        return 4;
    }

    ncnn::Net tail_net;
    const bool use_tail_subgraph = std::strlen(tail_param_path) > 0 || std::strlen(tail_bin_path) > 0;
    if (use_tail_subgraph) {
        if (std::strlen(tail_param_path) == 0 || std::strlen(tail_bin_path) == 0) {
            std::cerr << "--tail-param and --tail-bin must be provided together\n";
            return 4;
        }
        tail_net.opt.use_vulkan_compute = false;
        tail_net.opt.num_threads = threads;
        tail_net.opt.use_packing_layout = packing != 0;
        if (tail_net.load_param(tail_param_path) != 0) {
            std::cerr << "failed to load tail param: " << tail_param_path << "\n";
            return 4;
        }
        if (tail_net.load_model(tail_bin_path) != 0) {
            std::cerr << "failed to load tail bin: " << tail_bin_path << "\n";
            return 4;
        }
    }

    const std::vector<const char*>& input_names = net.input_names();
    const std::vector<const char*>& output_names = net.output_names();
    if (input_names.empty() || output_names.empty()) {
        std::cerr << "model has empty input/output names\n";
        return 5;
    }
    const char* input_name = input_names[0];
    const char* output_name = std::strlen(output_arg) > 0 ? output_arg : output_names[0];

    std::vector<ncnn::Mat> inputs;
    if (std::strlen(input_bin) > 0) {
        try {
            inputs = read_input_tensors(input_bin, input_size);
        } catch (const std::exception& exc) {
            std::cerr << exc.what() << "\n";
            return 6;
        }
    } else {
        ncnn::Mat input(input_size, input_size, 3);
        input.fill(0.01f);
        inputs.push_back(input);
    }

    std::vector<ncnn::Mat> taps;
    taps.reserve(inputs.size());
    for (const ncnn::Mat& input : inputs) {
        ncnn::Mat tap;
        const int ret = extract_head(net, input_name, tap_blob, input, tap);
        if (ret != 0) {
            std::cerr << "head extract failed: " << ret << "\n";
            return 7;
        }
        taps.push_back(tap.clone());
    }

    ncnn::Mat baseline_output;
    ncnn::Mat replay_output;
    int ret = extract_full(net, input_name, output_name, inputs[0], baseline_output);
    if (ret != 0) {
        std::cerr << "baseline extract failed: " << ret << "\n";
        return 8;
    }
    ret = use_tail_subgraph
        ? extract_full(tail_net, tail_input_name_arg, output_name, taps[0], replay_output)
        : extract_tail_replay(net, tap_blob, output_name, taps[0], replay_output);
    if (ret != 0) {
        std::cerr << "tail replay extract failed: " << ret << "\n";
        return 9;
    }
    const Diff diff = compare_mat(baseline_output, replay_output);

    auto time_full = [&]() {
        std::vector<double> values;
        values.reserve(static_cast<size_t>(runs) * inputs.size());
        ncnn::Mat out;
        for (int i = 0; i < warmup; ++i) {
            extract_full(net, input_name, output_name, inputs[0], out);
        }
        for (int r = 0; r < runs; ++r) {
            for (const ncnn::Mat& input : inputs) {
                const auto t0 = std::chrono::high_resolution_clock::now();
                const int local_ret = extract_full(net, input_name, output_name, input, out);
                const auto t1 = std::chrono::high_resolution_clock::now();
                if (local_ret != 0) {
                    throw std::runtime_error("full timing extract failed");
                }
                values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
        return summarize(values);
    };
    auto time_head = [&]() {
        std::vector<double> values;
        values.reserve(static_cast<size_t>(runs) * inputs.size());
        ncnn::Mat tap;
        for (int i = 0; i < warmup; ++i) {
            extract_head(net, input_name, tap_blob, inputs[0], tap);
        }
        for (int r = 0; r < runs; ++r) {
            for (const ncnn::Mat& input : inputs) {
                const auto t0 = std::chrono::high_resolution_clock::now();
                const int local_ret = extract_head(net, input_name, tap_blob, input, tap);
                const auto t1 = std::chrono::high_resolution_clock::now();
                if (local_ret != 0) {
                    throw std::runtime_error("head timing extract failed");
                }
                values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
        return summarize(values);
    };
    auto time_tail = [&]() {
        std::vector<double> values;
        values.reserve(static_cast<size_t>(runs) * taps.size());
        ncnn::Mat out;
        for (int i = 0; i < warmup; ++i) {
            if (use_tail_subgraph) {
                extract_full(tail_net, tail_input_name_arg, output_name, taps[0], out);
            } else {
                extract_tail_replay(net, tap_blob, output_name, taps[0], out);
            }
        }
        for (int r = 0; r < runs; ++r) {
            for (const ncnn::Mat& tap : taps) {
                const auto t0 = std::chrono::high_resolution_clock::now();
                const int local_ret = use_tail_subgraph
                    ? extract_full(tail_net, tail_input_name_arg, output_name, tap, out)
                    : extract_tail_replay(net, tap_blob, output_name, tap, out);
                const auto t1 = std::chrono::high_resolution_clock::now();
                if (local_ret != 0) {
                    throw std::runtime_error("tail timing extract failed");
                }
                values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
        return summarize(values);
    };

    Stats full_stats;
    Stats head_stats;
    Stats tail_stats;
    try {
        full_stats = time_full();
        head_stats = time_head();
        tail_stats = time_tail();
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 10;
    }

    std::cout << "{\n"
              << "  \"param\": \"" << param_path << "\",\n"
              << "  \"bin\": \"" << bin_path << "\",\n"
              << "  \"tail_param\": \"" << tail_param_path << "\",\n"
              << "  \"tail_bin\": \"" << tail_bin_path << "\",\n"
              << "  \"tail_input\": \"" << tail_input_name_arg << "\",\n"
              << "  \"tail_mode\": \"" << (use_tail_subgraph ? "tail_subgraph" : "full_graph_replay") << "\",\n"
              << "  \"input\": \"" << input_name << "\",\n"
              << "  \"tap_blob\": \"" << tap_blob << "\",\n"
              << "  \"output\": \"" << output_name << "\",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"input_bin\": \"" << input_bin << "\",\n"
              << "  \"input_samples\": " << inputs.size() << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
              << "  \"warmup\": " << warmup << ",\n"
              << "  \"runs\": " << runs << ",\n"
              << "  \"tap_shape\": [" << taps[0].w << ", " << taps[0].h << ", " << taps[0].c << ", " << taps[0].dims << ", " << taps[0].elempack << "],\n"
              << "  \"output_shape\": [" << baseline_output.w << ", " << baseline_output.h << ", " << baseline_output.c << ", " << baseline_output.dims << ", " << baseline_output.elempack << "],\n"
              << "  \"replay_diff\": {\"count\": " << diff.count << ", \"mean_abs\": " << diff.mean_abs
              << ", \"max_abs\": " << diff.max_abs << ", \"cosine\": " << diff.cosine << "},\n";
    print_stats_json("full", full_stats, true);
    print_stats_json("head", head_stats, true);
    print_stats_json("tail_replay", tail_stats, false);
    std::cout << "}\n";
    return 0;
}

