#include "net.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kTensorMagic = 0x4E54454Eu; // NTEN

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

template <typename T>
bool read_value(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(f);
}

std::string json_escape(const std::string& raw) {
    std::ostringstream out;
    for (char ch : raw) {
        switch (ch) {
        case '\\':
            out << "\\\\";
            break;
        case '"':
            out << "\\\"";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            out << ch;
            break;
        }
    }
    return out.str();
}

template <typename T>
void print_json_array(std::ostream& os, const std::vector<T>& values) {
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) {
            os << ", ";
        }
        os << values[i];
    }
    os << "]";
}

void print_json_string_array(std::ostream& os, const std::vector<std::string>& values) {
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) {
            os << ", ";
        }
        os << "\"" << json_escape(values[i]) << "\"";
    }
    os << "]";
}

std::vector<ncnn::Mat> read_input_tensors(const std::string& path, int expected_size, int input_limit) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("failed to open input tensor file: " + path);
    }

    uint32_t magic = 0;
    uint32_t count = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t c = 0;
    if (!read_value(f, magic) || !read_value(f, count) || !read_value(f, w) || !read_value(f, h) || !read_value(f, c) ||
        magic != kTensorMagic) {
        throw std::runtime_error("invalid input tensor file");
    }
    if (w != static_cast<uint32_t>(expected_size) || h != static_cast<uint32_t>(expected_size) || c != 3u) {
        throw std::runtime_error("input tensor shape mismatch");
    }

    const size_t values = static_cast<size_t>(w) * h * c;
    const uint32_t keep = input_limit > 0 ? std::min<uint32_t>(count, static_cast<uint32_t>(input_limit)) : count;
    std::vector<ncnn::Mat> tensors;
    tensors.reserve(keep);
    for (uint32_t i = 0; i < count; ++i) {
        ncnn::Mat mat(static_cast<int>(w), static_cast<int>(h), static_cast<int>(c));
        f.read(reinterpret_cast<char*>(static_cast<float*>(mat)), static_cast<std::streamsize>(values * sizeof(float)));
        if (!f) {
            throw std::runtime_error("truncated input tensor file");
        }
        if (i < keep) {
            tensors.push_back(mat);
        }
    }
    return tensors;
}

std::vector<ncnn::Mat> make_inputs(const std::string& input_bin, int input_size, int input_limit) {
    if (!input_bin.empty()) {
        return read_input_tensors(input_bin, input_size, input_limit);
    }
    const int count = std::max(1, input_limit);
    std::vector<ncnn::Mat> inputs;
    inputs.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        ncnn::Mat mat(input_size, input_size, 3);
        mat.fill(0.01f + 0.001f * static_cast<float>(i));
        inputs.push_back(mat);
    }
    return inputs;
}

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double min = 0.0;
    double max = 0.0;
};

Stats summarize(std::vector<double> values) {
    Stats s;
    if (values.empty()) {
        return s;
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
    s.mean = sum / static_cast<double>(values.size());
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.min = values.front();
    s.max = values.back();
    return s;
}

std::vector<int> layer_blob_producers(const ncnn::Net& net, const std::vector<int>& blob_indexes) {
    std::vector<int> producers;
    const std::vector<ncnn::Blob>& blobs = net.blobs();
    producers.reserve(blob_indexes.size());
    for (int idx : blob_indexes) {
        producers.push_back(idx >= 0 && idx < static_cast<int>(blobs.size()) ? blobs[static_cast<size_t>(idx)].producer : -1);
    }
    return producers;
}

std::vector<std::string> layer_blob_names(const ncnn::Net& net, const std::vector<int>& blob_indexes) {
    std::vector<std::string> names;
    const std::vector<ncnn::Blob>& blobs = net.blobs();
    names.reserve(blob_indexes.size());
    for (int idx : blob_indexes) {
#if NCNN_STRING
        names.push_back(idx >= 0 && idx < static_cast<int>(blobs.size()) ? blobs[static_cast<size_t>(idx)].name : "");
#else
        names.push_back(std::to_string(idx));
#endif
    }
    return names;
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = arg_value(argc, argv, "--param", "");
    const std::string bin_path = arg_value(argc, argv, "--bin", "");
    const std::string input_bin = arg_value(argc, argv, "--input-bin", "");
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int input_limit = int_arg(argc, argv, "--input-limit", 1);
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int packing = int_arg(argc, argv, "--packing", 1);
    const int warmup = int_arg(argc, argv, "--warmup", 1);
    const int runs = int_arg(argc, argv, "--runs", 1);
    const int extract_type = int_arg(argc, argv, "--extract-type", 1);
    const int max_layers = int_arg(argc, argv, "--max-layers", 0);

    if (param_path.empty() || bin_path.empty()) {
        std::cerr << "Usage: ncnn_extract_profile --param model.param --bin model.bin "
                  << "[--input-bin tensors.bin --input-size 640 --input-limit 1 --threads 8 "
                  << "--packing 1 --warmup 1 --runs 1 --extract-type 1 --max-layers 0]\n";
        return 2;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;

    if (net.load_param(param_path.c_str()) != 0) {
        std::cerr << "failed to load param: " << param_path << "\n";
        return 3;
    }
    if (net.load_model(bin_path.c_str()) != 0) {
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
    try {
        inputs = make_inputs(input_bin, input_size, input_limit);
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 6;
    }
    if (inputs.empty()) {
        std::cerr << "no input tensors\n";
        return 7;
    }

    for (int i = 0; i < warmup; ++i) {
        ncnn::Mat out;
        ncnn::Extractor ex = net.create_extractor();
        ex.set_light_mode(false);
        ex.input(input_names[0], inputs[0]);
        ex.extract(output_names[0], out);
    }

    const std::vector<ncnn::Layer*>& layers = net.layers();
    const std::vector<ncnn::Blob>& blobs = net.blobs();

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"param\": \"" << json_escape(param_path) << "\",\n";
    std::cout << "  \"bin\": \"" << json_escape(bin_path) << "\",\n";
    std::cout << "  \"input\": \"" << json_escape(input_names[0]) << "\",\n";
    std::cout << "  \"output\": \"" << json_escape(output_names[0]) << "\",\n";
    std::cout << "  \"input_size\": " << input_size << ",\n";
    std::cout << "  \"input_bin\": \"" << json_escape(input_bin) << "\",\n";
    std::cout << "  \"input_samples\": " << inputs.size() << ",\n";
    std::cout << "  \"threads\": " << threads << ",\n";
    std::cout << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n";
    std::cout << "  \"warmup\": " << warmup << ",\n";
    std::cout << "  \"runs\": " << runs << ",\n";
    std::cout << "  \"extract_type\": " << extract_type << ",\n";
    std::cout << "  \"scope\": \"cumulative_extract_per_top_blob\",\n";
    std::cout << "  \"rows\": [\n";

    bool first_row = true;
    int measured_layers = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
        if (max_layers > 0 && measured_layers >= max_layers) {
            break;
        }
        const ncnn::Layer* layer = layers[li];
        if (!layer || layer->tops.empty()) {
            continue;
        }
        ++measured_layers;

        const std::vector<int> bottom_producers = layer_blob_producers(net, layer->bottoms);
        const std::vector<std::string> bottom_names = layer_blob_names(net, layer->bottoms);
        const std::vector<std::string> top_names = layer_blob_names(net, layer->tops);

        for (int top_index : layer->tops) {
            if (top_index < 0 || top_index >= static_cast<int>(blobs.size())) {
                continue;
            }
            const ncnn::Blob& blob = blobs[static_cast<size_t>(top_index)];
#if NCNN_STRING
            const std::string target_blob = blob.name;
            const std::string layer_type = layer->type;
            const std::string layer_name = layer->name;
#else
            const std::string target_blob = std::to_string(top_index);
            const std::string layer_type = std::to_string(layer->typeindex);
            const std::string layer_name = std::to_string(li);
#endif
            if (target_blob.empty()) {
                continue;
            }

            std::vector<double> values;
            values.reserve(static_cast<size_t>(runs) * inputs.size());
            ncnn::Mat out;
            int last_ret = 0;
            for (int r = 0; r < runs; ++r) {
                for (const ncnn::Mat& input : inputs) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.set_light_mode(false);
                    ex.input(input_names[0], input);
                    const auto t0 = std::chrono::high_resolution_clock::now();
                    last_ret = ex.extract(target_blob.c_str(), out, extract_type);
                    const auto t1 = std::chrono::high_resolution_clock::now();
                    if (last_ret != 0) {
                        break;
                    }
                    values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                if (last_ret != 0) {
                    break;
                }
            }
            if (last_ret != 0 || values.empty()) {
                continue;
            }

            const Stats s = summarize(values);
            if (!first_row) {
                std::cout << ",\n";
            }
            first_row = false;
            std::cout << "    {\n";
            std::cout << "      \"layer_index\": " << li << ",\n";
            std::cout << "      \"layer_type\": \"" << json_escape(layer_type) << "\",\n";
            std::cout << "      \"layer_name\": \"" << json_escape(layer_name) << "\",\n";
            std::cout << "      \"bottoms\": ";
            print_json_array(std::cout, layer->bottoms);
            std::cout << ",\n";
            std::cout << "      \"bottom_names\": ";
            print_json_string_array(std::cout, bottom_names);
            std::cout << ",\n";
            std::cout << "      \"bottom_producers\": ";
            print_json_array(std::cout, bottom_producers);
            std::cout << ",\n";
            std::cout << "      \"tops\": ";
            print_json_array(std::cout, layer->tops);
            std::cout << ",\n";
            std::cout << "      \"top_names\": ";
            print_json_string_array(std::cout, top_names);
            std::cout << ",\n";
            std::cout << "      \"target_top\": " << top_index << ",\n";
            std::cout << "      \"target_blob\": \"" << json_escape(target_blob) << "\",\n";
            std::cout << "      \"mean_ms\": " << s.mean << ",\n";
            std::cout << "      \"p50_ms\": " << s.p50 << ",\n";
            std::cout << "      \"p95_ms\": " << s.p95 << ",\n";
            std::cout << "      \"min_ms\": " << s.min << ",\n";
            std::cout << "      \"max_ms\": " << s.max << ",\n";
            std::cout << "      \"measurements\": " << values.size() << ",\n";
            std::cout << "      \"out_w\": " << out.w << ",\n";
            std::cout << "      \"out_h\": " << out.h << ",\n";
            std::cout << "      \"out_c\": " << out.c << ",\n";
            std::cout << "      \"out_dims\": " << out.dims << ",\n";
            std::cout << "      \"out_elempack\": " << out.elempack << ",\n";
            std::cout << "      \"out_elemsize\": " << out.elemsize << "\n";
            std::cout << "    }";
        }
    }

    std::cout << "\n  ]\n";
    std::cout << "}\n";
    return 0;
}

