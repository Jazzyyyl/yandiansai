#include "net.h"
#include "yolo_tail_decode.h"

#include <algorithm>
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

constexpr uint32_t kTensorMagic = 0x4E54454Eu; // NTEN

struct DiffStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
};

struct Aggregate {
    int pairs = 0;
    double input_max_abs = 0.0;
    double input_mean_abs_sum = 0.0;
    double output_max_abs = 0.0;
    double output_mean_abs_sum = 0.0;
    int kept_match = 0;
    int top_class_match = 0;
    double top_iou_sum = 0.0;
    double top_iou_min = 1.0;
    double top_score_diff_sum = 0.0;
    double top_score_diff_max = 0.0;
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

float float_arg(int argc, char** argv, const char* key, float fallback) {
    return std::strtof(arg_value(argc, argv, key, std::to_string(fallback).c_str()).c_str(), nullptr);
}

template <typename T>
bool read_value(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(f);
}

std::vector<ncnn::Mat> read_input_tensors(const std::string& path, int expected_size) {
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
    if (count < 2 || (count % 2) != 0 ||
        w != static_cast<uint32_t>(expected_size) || h != static_cast<uint32_t>(expected_size) || c != 3u) {
        throw std::runtime_error("input tensor shape mismatch; expected paired CHW tensors");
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

DiffStats diff_stats(const ncnn::Mat& a, const ncnn::Mat& b) {
    DiffStats stats;
    if (a.total() != b.total() || a.empty() || b.empty()) return stats;
    const float* pa = a;
    const float* pb = b;
    double sum = 0.0;
    for (size_t i = 0; i < a.total(); ++i) {
        const double err = std::fabs(static_cast<double>(pa[i]) - static_cast<double>(pb[i]));
        stats.max_abs = std::max(stats.max_abs, err);
        sum += err;
    }
    stats.mean_abs = sum / static_cast<double>(a.total());
    return stats;
}

phytium::TensorMeta make_meta(int width, int height, int input_size) {
    phytium::TensorMeta meta;
    meta.orig_w = width;
    meta.orig_h = height;
    meta.gain = std::min(static_cast<float>(input_size) / static_cast<float>(height),
                         static_cast<float>(input_size) / static_cast<float>(width));
    const int new_w = static_cast<int>(std::round(width * meta.gain));
    const int new_h = static_cast<int>(std::round(height * meta.gain));
    meta.pad_x = (input_size - new_w) / 2.0f;
    meta.pad_y = (input_size - new_h) / 2.0f;
    return meta;
}

std::vector<phytium::Detection> kept_detections(
    const ncnn::Mat& output,
    phytium::OutputProfile profile,
    const phytium::TensorMeta& meta,
    int input_size,
    const phytium::DflDecodeConfig& dfl_config,
    float conf,
    float iou,
    int max_keep
) {
    std::vector<phytium::Detection> dets;
    if (profile == phytium::OutputProfile::Tail301Fast) {
        dets = phytium::decode_tail301(output, meta, input_size, dfl_config, conf);
    } else {
        dets = phytium::decode_out0(output, meta, conf);
    }
    std::vector<int> keep = phytium::nms_indices(dets, iou, max_keep);
    std::vector<phytium::Detection> kept;
    kept.reserve(keep.size());
    for (int idx : keep) {
        kept.push_back(dets[static_cast<size_t>(idx)]);
    }
    std::sort(kept.begin(), kept.end(), [](const phytium::Detection& a, const phytium::Detection& b) {
        return a.score > b.score;
    });
    return kept;
}

void print_detection_json(const phytium::Detection* det) {
    if (!det) {
        std::cout << "null";
        return;
    }
    std::cout << "{"
              << "\"class_id\": " << det->class_id
              << ", \"score\": " << det->score
              << ", \"x1\": " << det->x1
              << ", \"y1\": " << det->y1
              << ", \"x2\": " << det->x2
              << ", \"y2\": " << det->y2
              << "}";
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = arg_value(argc, argv, "--param", "");
    const std::string bin_path = arg_value(argc, argv, "--bin", "");
    const std::string input_bin = arg_value(argc, argv, "--input-bin", "");
    const std::string output_name_arg = arg_value(argc, argv, "--output-blob", "");
    const std::string output_profile_arg = arg_value(argc, argv, "--output-profile", "out0_baseline");
    const std::string dfl_layout_arg = arg_value(argc, argv, "--dfl-layout", "coord_bin");
    const std::string dfl_centers_arg = arg_value(argc, argv, "--dfl-centers", "");
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int width = int_arg(argc, argv, "--width", 1280);
    const int height = int_arg(argc, argv, "--height", 720);
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int packing = int_arg(argc, argv, "--packing", 1);
    const int max_keep = int_arg(argc, argv, "--max-keep", 300);
    const int dfl_regmax = int_arg(argc, argv, "--dfl-regmax", 0);
    const float dfl_rp_range = float_arg(argc, argv, "--dfl-rp-range", 0.0f);
    const float conf = float_arg(argc, argv, "--conf", 0.25f);
    const float iou = float_arg(argc, argv, "--iou", 0.45f);

    if (param_path.empty() || bin_path.empty() || input_bin.empty()) {
        std::cerr << "Usage: ncnn_compare_input_pair --param model.param --bin model.bin --input-bin pair.bin "
                  << "[--width 1280 --height 720 --input-size 640 --threads 8 --packing 1]\n";
        return 2;
    }

    std::vector<ncnn::Mat> inputs;
    try {
        inputs = read_input_tensors(input_bin, input_size);
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 3;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    if (net.load_param(param_path.c_str()) != 0) {
        std::cerr << "failed to load param: " << param_path << "\n";
        return 4;
    }
    if (net.load_model(bin_path.c_str()) != 0) {
        std::cerr << "failed to load bin: " << bin_path << "\n";
        return 5;
    }

    const std::vector<const char*>& input_names = net.input_names();
    if (input_names.empty()) {
        std::cerr << "model has empty input names\n";
        return 6;
    }
    phytium::OutputProfile output_profile;
    phytium::DflDecodeConfig dfl_config;
    try {
        output_profile = phytium::parse_output_profile(output_profile_arg);
        dfl_config = phytium::make_dfl_decode_config(
            phytium::parse_dfl_layout(dfl_layout_arg),
            dfl_regmax,
            dfl_rp_range,
            dfl_centers_arg
        );
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 7;
    }
    if (output_profile == phytium::OutputProfile::PerLevelTailFast) {
        std::cerr << "perlevel_tail_fast is not supported by this minimal pair comparator\n";
        return 8;
    }
    const char* output_name = output_name_arg.empty()
        ? phytium::output_blob_for_profile(output_profile, "")
        : phytium::output_blob_for_profile(output_profile, output_name_arg.c_str());

    const phytium::TensorMeta meta = make_meta(width, height, input_size);
    Aggregate agg;
    const size_t pair_count = inputs.size() / 2;
    size_t first_baseline_kept = 0;
    size_t first_candidate_kept = 0;
    phytium::Detection first_top0;
    phytium::Detection first_top1;
    bool first_has_top0 = false;
    bool first_has_top1 = false;
    for (size_t pair = 0; pair < pair_count; ++pair) {
        ncnn::Mat out0;
        ncnn::Mat out1;
        for (int side = 0; side < 2; ++side) {
            ncnn::Extractor ex = net.create_extractor();
            ex.input(input_names[0], inputs[pair * 2 + static_cast<size_t>(side)]);
            ncnn::Mat& out = side == 0 ? out0 : out1;
            const int ret = ex.extract(output_name, out);
            if (ret != 0) {
                std::cerr << "extract failed: " << ret << "\n";
                return 9;
            }
        }

        const DiffStats input_diff = diff_stats(inputs[pair * 2], inputs[pair * 2 + 1]);
        const DiffStats output_diff = diff_stats(out0, out1);
        std::vector<phytium::Detection> keep0 = kept_detections(out0, output_profile, meta, input_size, dfl_config, conf, iou, max_keep);
        std::vector<phytium::Detection> keep1 = kept_detections(out1, output_profile, meta, input_size, dfl_config, conf, iou, max_keep);
        const phytium::Detection* top0 = keep0.empty() ? nullptr : &keep0[0];
        const phytium::Detection* top1 = keep1.empty() ? nullptr : &keep1[0];
        const double top_iou = top0 && top1 ? phytium::box_iou(*top0, *top1) : (top0 == nullptr && top1 == nullptr ? 1.0 : 0.0);
        const double top_score_diff = top0 && top1 ? std::fabs(static_cast<double>(top0->score) - static_cast<double>(top1->score)) : 0.0;
        const bool top_class_match = (top0 == nullptr && top1 == nullptr) || (top0 && top1 && top0->class_id == top1->class_id);

        ++agg.pairs;
        agg.input_max_abs = std::max(agg.input_max_abs, input_diff.max_abs);
        agg.input_mean_abs_sum += input_diff.mean_abs;
        agg.output_max_abs = std::max(agg.output_max_abs, output_diff.max_abs);
        agg.output_mean_abs_sum += output_diff.mean_abs;
        if (keep0.size() == keep1.size()) {
            ++agg.kept_match;
        }
        if (top_class_match) {
            ++agg.top_class_match;
        }
        agg.top_iou_sum += top_iou;
        agg.top_iou_min = std::min(agg.top_iou_min, top_iou);
        agg.top_score_diff_sum += top_score_diff;
        agg.top_score_diff_max = std::max(agg.top_score_diff_max, top_score_diff);

        if (pair == 0) {
            first_baseline_kept = keep0.size();
            first_candidate_kept = keep1.size();
            if (top0) {
                first_top0 = *top0;
                first_has_top0 = true;
            }
            if (top1) {
                first_top1 = *top1;
                first_has_top1 = true;
            }
        }
    }
    const double pairs = static_cast<double>(std::max(agg.pairs, 1));
    const double input_mean_abs = agg.input_mean_abs_sum / pairs;
    const double output_mean_abs = agg.output_mean_abs_sum / pairs;
    const double kept_match_rate = static_cast<double>(agg.kept_match) / pairs;
    const double top_class_match_rate = static_cast<double>(agg.top_class_match) / pairs;
    const double top_iou_mean = agg.top_iou_sum / pairs;
    const double top_score_diff_mean = agg.top_score_diff_sum / pairs;

    std::cout << "{\n"
              << "  \"param\": \"" << param_path << "\",\n"
              << "  \"bin\": \"" << bin_path << "\",\n"
              << "  \"input_bin\": \"" << input_bin << "\",\n"
              << "  \"output\": \"" << output_name << "\",\n"
              << "  \"output_profile\": \"" << phytium::output_profile_name(output_profile) << "\",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"width\": " << width << ",\n"
              << "  \"height\": " << height << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
              << "  \"conf\": " << conf << ",\n"
              << "  \"iou\": " << iou << ",\n"
              << "  \"pairs\": " << agg.pairs << ",\n"
              << "  \"input_diff\": {\"max_abs\": " << agg.input_max_abs << ", \"mean_abs\": " << input_mean_abs << "},\n"
              << "  \"output_diff\": {\"max_abs\": " << agg.output_max_abs << ", \"mean_abs\": " << output_mean_abs << "},\n"
              << "  \"kept_match_rate\": " << kept_match_rate << ",\n"
              << "  \"top_class_match_rate\": " << top_class_match_rate << ",\n"
              << "  \"top_iou_mean\": " << top_iou_mean << ",\n"
              << "  \"top_iou_min\": " << agg.top_iou_min << ",\n"
              << "  \"top_score_diff_mean\": " << top_score_diff_mean << ",\n"
              << "  \"top_score_diff_max\": " << agg.top_score_diff_max << ",\n"
              << "  \"baseline_kept\": " << first_baseline_kept << ",\n"
              << "  \"candidate_kept\": " << first_candidate_kept << ",\n"
              << "  \"top_class_match\": " << (top_class_match_rate >= 1.0 ? "true" : "false") << ",\n"
              << "  \"top_iou\": " << top_iou_mean << ",\n"
              << "  \"top_score_diff\": " << top_score_diff_mean << ",\n"
              << "  \"baseline_top\": ";
    print_detection_json(first_has_top0 ? &first_top0 : nullptr);
    std::cout << ",\n"
              << "  \"candidate_top\": ";
    print_detection_json(first_has_top1 ? &first_top1 : nullptr);
    std::cout << "\n"
              << "}\n";
    return 0;
}

