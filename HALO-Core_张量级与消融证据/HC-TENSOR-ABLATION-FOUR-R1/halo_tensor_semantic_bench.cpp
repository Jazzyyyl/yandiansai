#include "net.h"
#include "yolo_tail_decode.h"
#include "halo_d4_video_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kTensorMagic = 0x4E54454Eu;

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    double stddev = 0.0;
    double cv_percent = 0.0;
};

const char* value_after(int argc, char** argv, const char* key, const char* fallback) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::strcmp(argv[index], key) == 0) {
            return argv[index + 1];
        }
    }
    return fallback;
}

int int_after(int argc, char** argv, const char* key, int fallback) {
    return std::atoi(value_after(argc, argv, key, std::to_string(fallback).c_str()));
}

float float_after(int argc, char** argv, const char* key, float fallback) {
    return std::strtof(value_after(argc, argv, key, std::to_string(fallback).c_str()), nullptr);
}

template<typename T>
bool read_value(std::ifstream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

std::vector<ncnn::Mat> read_inputs(const std::string& path, int expected_size) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open input tensor file: " + path);
    }
    uint32_t magic = 0;
    uint32_t count = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    if (!read_value(stream, magic) || !read_value(stream, count) || !read_value(stream, width) ||
        !read_value(stream, height) || !read_value(stream, channels) || magic != kTensorMagic) {
        throw std::runtime_error("invalid NTEN header");
    }
    if (width != static_cast<uint32_t>(expected_size) || height != static_cast<uint32_t>(expected_size) ||
        channels != 3u || count == 0u) {
        throw std::runtime_error("NTEN shape/count mismatch");
    }
    const size_t values = static_cast<size_t>(width) * height * channels;
    std::vector<ncnn::Mat> inputs;
    inputs.reserve(count);
    for (uint32_t index = 0; index < count; ++index) {
        ncnn::Mat input(static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels));
        stream.read(reinterpret_cast<char*>(static_cast<float*>(input)),
                    static_cast<std::streamsize>(values * sizeof(float)));
        if (!stream) {
            throw std::runtime_error("truncated NTEN payload");
        }
        inputs.push_back(input);
    }
    char trailing = 0;
    if (stream.read(&trailing, 1)) {
        throw std::runtime_error("unexpected trailing NTEN bytes");
    }
    return inputs;
}

Stats summarize(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::runtime_error("empty timing vector");
    }
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double value : sorted) {
        sum += value;
    }
    const double mean = sum / static_cast<double>(sorted.size());
    double square_sum = 0.0;
    for (double value : sorted) {
        const double delta = value - mean;
        square_sum += delta * delta;
    }
    auto percentile = [&](double fraction) {
        const double position = (sorted.size() - 1) * fraction;
        const size_t lower = static_cast<size_t>(position);
        const size_t upper = std::min(lower + 1, sorted.size() - 1);
        const double weight = position - lower;
        return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
    };
    Stats output;
    output.mean = mean;
    output.p50 = percentile(0.50);
    output.p95 = percentile(0.95);
    output.minimum = sorted.front();
    output.maximum = sorted.back();
    output.stddev = sorted.size() > 1 ? std::sqrt(square_sum / static_cast<double>(sorted.size() - 1)) : 0.0;
    output.cv_percent = mean > 0.0 ? output.stddev / mean * 100.0 : 0.0;
    return output;
}

void print_stats(const char* name, const Stats& stats, bool comma) {
    std::cout << "    \"" << name << "\": {"
              << "\"mean_ms\": " << stats.mean << ", "
              << "\"p50_ms\": " << stats.p50 << ", "
              << "\"p95_ms\": " << stats.p95 << ", "
              << "\"min_ms\": " << stats.minimum << ", "
              << "\"max_ms\": " << stats.maximum << ", "
              << "\"std_ms\": " << stats.stddev << ", "
              << "\"cv_percent\": " << stats.cv_percent << "}"
              << (comma ? "," : "") << "\n";
}

void set_optional(bool& option, int value) {
    if (value >= 0) {
        option = value != 0;
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = value_after(argc, argv, "--param", "");
    const std::string model_path = value_after(argc, argv, "--bin", "");
    const std::string input_path = value_after(argc, argv, "--input-bin", "");
    const std::string profile = value_after(argc, argv, "--profile", "halo_d4");
    const std::string output_name = value_after(argc, argv, "--output", "out0");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int packing = int_after(argc, argv, "--packing", 1);
    const int warmup = int_after(argc, argv, "--warmup", 10);
    const int runs = int_after(argc, argv, "--runs", 1);
    const int topk = int_after(argc, argv, "--topk", 1000);
    const int max_keep = int_after(argc, argv, "--max-keep", 300);
    const int fp16_packed = int_after(argc, argv, "--fp16-packed", -1);
    const int fp16_storage = int_after(argc, argv, "--fp16-storage", -1);
    const int fp16_arithmetic = int_after(argc, argv, "--fp16-arithmetic", -1);
    const int bf16_storage = int_after(argc, argv, "--bf16-storage", -1);
    const float confidence = float_after(argc, argv, "--conf", 0.25f);
    const float iou = float_after(argc, argv, "--iou", 0.7f);

    if (param_path.empty() || model_path.empty() || input_path.empty() || threads <= 0 || warmup < 0 || runs <= 0) {
        std::cerr << "Usage: halo_tensor_semantic_bench --param P --bin B --input-bin I "
                     "--profile original_yolo|halo_d4 [--output out0 --threads 8 --packing 1 "
                     "--warmup 10 --runs 1 --conf 0.25 --iou 0.7 --topk 1000 --max-keep 300]\n";
        return 2;
    }
    if (profile != "original_yolo" && profile != "halo_d4") {
        std::cerr << "unsupported --profile\n";
        return 2;
    }

    std::vector<ncnn::Mat> inputs;
    try {
        inputs = read_inputs(input_path, input_size);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 3;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    set_optional(net.opt.use_fp16_packed, fp16_packed);
    set_optional(net.opt.use_fp16_storage, fp16_storage);
    set_optional(net.opt.use_fp16_arithmetic, fp16_arithmetic);
    set_optional(net.opt.use_bf16_storage, bf16_storage);
    if (net.load_param(param_path.c_str()) != 0 || net.load_model(model_path.c_str()) != 0) {
        std::cerr << "failed to load NCNN model\n";
        return 4;
    }
    const std::vector<const char*>& input_names = net.input_names();
    if (input_names.empty()) {
        std::cerr << "model has no input\n";
        return 5;
    }
    phytium::TensorMeta metadata;
    metadata.orig_h = input_size;
    metadata.orig_w = input_size;
    metadata.gain = 1.0f;
    metadata.pad_x = 0.0f;
    metadata.pad_y = 0.0f;

    auto execute = [&](const ncnn::Mat& input, bool timed,
                       std::vector<double>& inference_values,
                       std::vector<double>& decode_values,
                       std::vector<double>& nms_values,
                       std::vector<double>& total_values,
                       std::vector<double>& candidate_values,
                       std::vector<double>& keep_values,
                       ncnn::Mat& last_output) -> int {
        const auto start = std::chrono::high_resolution_clock::now();
        ncnn::Extractor extractor = net.create_extractor();
        extractor.input(input_names[0], input);
        const int result = extractor.extract(output_name.c_str(), last_output);
        const auto inference_end = std::chrono::high_resolution_clock::now();
        if (result != 0) {
            return result;
        }
        size_t candidates = 0;
        size_t kept = 0;
        if (profile == "halo_d4") {
            halo_video::DecodeResult decoded = halo_video::decode_d4(last_output, confidence, topk);
            candidates = decoded.detections.size();
            const auto decode_end = std::chrono::high_resolution_clock::now();
            std::vector<phytium::Detection> detections = halo_video::scale_after_nms(
                halo_video::nms(std::move(decoded.detections), iou, max_keep), metadata
            );
            kept = detections.size();
            const auto nms_end = std::chrono::high_resolution_clock::now();
            if (timed) {
                inference_values.push_back(std::chrono::duration<double, std::milli>(inference_end - start).count());
                decode_values.push_back(std::chrono::duration<double, std::milli>(decode_end - inference_end).count());
                nms_values.push_back(std::chrono::duration<double, std::milli>(nms_end - decode_end).count());
                total_values.push_back(std::chrono::duration<double, std::milli>(nms_end - start).count());
            }
        } else {
            std::vector<phytium::Detection> detections = phytium::decode_out0(last_output, metadata, confidence);
            candidates = detections.size();
            const auto decode_end = std::chrono::high_resolution_clock::now();
            std::vector<int> keep = phytium::nms_indices(detections, iou, max_keep);
            kept = keep.size();
            const auto nms_end = std::chrono::high_resolution_clock::now();
            if (timed) {
                inference_values.push_back(std::chrono::duration<double, std::milli>(inference_end - start).count());
                decode_values.push_back(std::chrono::duration<double, std::milli>(decode_end - inference_end).count());
                nms_values.push_back(std::chrono::duration<double, std::milli>(nms_end - decode_end).count());
                total_values.push_back(std::chrono::duration<double, std::milli>(nms_end - start).count());
            }
        }
        if (timed) {
            candidate_values.push_back(static_cast<double>(candidates));
            keep_values.push_back(static_cast<double>(kept));
        }
        return 0;
    };

    std::vector<double> inference_values;
    std::vector<double> decode_values;
    std::vector<double> nms_values;
    std::vector<double> total_values;
    std::vector<double> candidate_values;
    std::vector<double> keep_values;
    ncnn::Mat output;
    for (int index = 0; index < warmup; ++index) {
        const int result = execute(inputs[static_cast<size_t>(index) % inputs.size()], false,
                                   inference_values, decode_values, nms_values, total_values,
                                   candidate_values, keep_values, output);
        if (result != 0) {
            std::cerr << "warmup extract failed: " << result << "\n";
            return 6;
        }
    }
    for (int run = 0; run < runs; ++run) {
        for (const ncnn::Mat& input : inputs) {
            const int result = execute(input, true, inference_values, decode_values, nms_values, total_values,
                                       candidate_values, keep_values, output);
            if (result != 0) {
                std::cerr << "formal extract failed: " << result << "\n";
                return 7;
            }
        }
    }

    const Stats inference = summarize(inference_values);
    const Stats decode = summarize(decode_values);
    const Stats nms = summarize(nms_values);
    const Stats total = summarize(total_values);
    const Stats candidates = summarize(candidate_values);
    const Stats kept = summarize(keep_values);
    auto option_json = [](int value) -> std::string {
        if (value < 0) {
            return "\"default\"";
        }
        return value ? "true" : "false";
    };
    std::cout << "{\n"
              << "  \"schema_version\": 1,\n"
              << "  \"experiment_id\": \"HC-TENSOR-ABLATION-FOUR-R1\",\n"
              << "  \"boundary\": \"NCNN extract(out0) + route-correct decode + class-aware NMS\",\n"
              << "  \"profile\": \"" << profile << "\",\n"
              << "  \"param\": \"" << param_path << "\",\n"
              << "  \"bin\": \"" << model_path << "\",\n"
              << "  \"input_bin\": \"" << input_path << "\",\n"
              << "  \"output\": \"" << output_name << "\",\n"
              << "  \"input_samples\": " << inputs.size() << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"packing\": " << (packing ? "true" : "false") << ",\n"
              << "  \"fp16_packed\": " << option_json(fp16_packed) << ",\n"
              << "  \"fp16_storage\": " << option_json(fp16_storage) << ",\n"
              << "  \"fp16_arithmetic\": " << option_json(fp16_arithmetic) << ",\n"
              << "  \"bf16_storage\": " << option_json(bf16_storage) << ",\n"
              << "  \"warmup\": " << warmup << ",\n"
              << "  \"runs\": " << runs << ",\n"
              << "  \"measurements\": " << total_values.size() << ",\n"
              << "  \"conf\": " << confidence << ",\n"
              << "  \"iou\": " << iou << ",\n"
              << "  \"topk\": " << topk << ",\n"
              << "  \"max_keep\": " << max_keep << ",\n"
              << "  \"output_shape\": [" << output.w << ", " << output.h << ", " << output.d << ", "
              << output.c << ", " << output.dims << ", " << output.elempack << "],\n"
              << "  \"timing\": {\n";
    print_stats("inference", inference, true);
    print_stats("decode", decode, true);
    print_stats("nms", nms, true);
    print_stats("semantic_core", total, false);
    std::cout << "  },\n"
              << "  \"mean_candidates\": " << candidates.mean << ",\n"
              << "  \"mean_kept\": " << kept.mean << "\n"
              << "}\n";
    return 0;
}
