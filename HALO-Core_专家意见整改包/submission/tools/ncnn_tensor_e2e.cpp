#include "net.h"
#include "yolo_tail_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kTensorMagic = 0x4E54454Eu; // NTEN

struct TensorMeta {
    int orig_h = 640;
    int orig_w = 640;
    float gain = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;
};

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double min = 0.0;
    double max = 0.0;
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

std::vector<std::string> split_csv_string(const std::string& raw) {
    std::vector<std::string> out;
    std::string item;
    for (char ch : raw) {
        if (ch == ',' || ch == ';') {
            if (!item.empty()) {
                out.push_back(item);
                item.clear();
            }
        } else if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
            item.push_back(ch);
        }
    }
    if (!item.empty()) {
        out.push_back(item);
    }
    return out;
}

std::vector<int> split_csv_int(const std::string& raw) {
    std::vector<std::string> tokens = split_csv_string(raw);
    std::vector<int> out;
    out.reserve(tokens.size());
    for (const std::string& token : tokens) {
        out.push_back(std::atoi(token.c_str()));
    }
    return out;
}

std::vector<float> split_csv_float(const std::string& raw) {
    std::vector<std::string> tokens = split_csv_string(raw);
    std::vector<float> out;
    out.reserve(tokens.size());
    for (const std::string& token : tokens) {
        out.push_back(std::strtof(token.c_str(), nullptr));
    }
    return out;
}

std::vector<phytium::DflDecodeConfig> make_perlevel_dfl_configs(
    const phytium::DflDecodeConfig& base,
    const std::vector<float>& rp_ranges,
    size_t count
) {
    std::vector<phytium::DflDecodeConfig> configs(count, base);
    if (!rp_ranges.empty()) {
        if (rp_ranges.size() != count) {
            throw std::runtime_error("--perlevel-rp-ranges length must match per-level output count");
        }
        for (size_t i = 0; i < count; ++i) {
            configs[i].rp_range = rp_ranges[i];
            configs[i].centers.clear();
        }
    }
    return configs;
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

bool extract_number(const std::string& obj, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) {
        return false;
    }
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) {
        return false;
    }
    ++p;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\r' || obj[p] == '\n')) {
        ++p;
    }
    char* end = nullptr;
    out = std::strtod(obj.c_str() + p, &end);
    return end != obj.c_str() + p;
}

std::vector<phytium::TensorMeta> default_meta(size_t count, int input_size) {
    std::vector<phytium::TensorMeta> metas(count);
    for (phytium::TensorMeta& m : metas) {
        m.orig_h = input_size;
        m.orig_w = input_size;
        m.gain = 1.0f;
        m.pad_x = 0.0f;
        m.pad_y = 0.0f;
    }
    return metas;
}

std::vector<phytium::TensorMeta> read_meta_json(const std::string& path, size_t count, int input_size) {
    if (path.empty()) {
        return default_meta(count, input_size);
    }
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("failed to open meta json: " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<phytium::TensorMeta> metas;
    size_t rows = text.find("\"rows\"");
    if (rows == std::string::npos) {
        return default_meta(count, input_size);
    }
    size_t p = text.find('{', rows);
    while (p != std::string::npos) {
        size_t q = text.find('}', p + 1);
        if (q == std::string::npos) {
            break;
        }
        const std::string obj = text.substr(p, q - p + 1);
        double v = 0.0;
        phytium::TensorMeta meta;
        if (extract_number(obj, "orig_h", v)) {
            meta.orig_h = static_cast<int>(v);
        }
        if (extract_number(obj, "orig_w", v)) {
            meta.orig_w = static_cast<int>(v);
        }
        if (extract_number(obj, "gain", v)) {
            meta.gain = static_cast<float>(v);
        }
        if (extract_number(obj, "pad_x", v)) {
            meta.pad_x = static_cast<float>(v);
        }
        if (extract_number(obj, "pad_y", v)) {
            meta.pad_y = static_cast<float>(v);
        }
        if (meta.orig_h <= 0 || meta.orig_w <= 0 || meta.gain <= 0.0f) {
            meta.orig_h = input_size;
            meta.orig_w = input_size;
            meta.gain = 1.0f;
            meta.pad_x = 0.0f;
            meta.pad_y = 0.0f;
        }
        metas.push_back(meta);
        if (metas.size() >= count) {
            break;
        }
        p = text.find('{', q + 1);
    }
    if (metas.size() < count) {
        std::vector<phytium::TensorMeta> fill = default_meta(count - metas.size(), input_size);
        metas.insert(metas.end(), fill.begin(), fill.end());
    }
    if (metas.size() > count) {
        metas.resize(count);
    }
    return metas;
}

Stats summarize(const std::vector<double>& values) {
    if (values.empty()) {
        return {};
    }
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double v : sorted) {
        sum += v;
    }
    auto pct = [&](double p) {
        const double pos = (sorted.size() - 1) * p;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, sorted.size() - 1);
        const double frac = pos - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };
    Stats s;
    s.mean = sum / sorted.size();
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.min = sorted.front();
    s.max = sorted.back();
    return s;
}

float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

float yolo_value(const ncnn::Mat& out, int anchor, int feature, int anchors, int features, bool feature_major) {
    const float* ptr = static_cast<const float*>(out);
    if (feature_major) {
        return ptr[static_cast<size_t>(feature) * anchors + anchor];
    }
    return ptr[static_cast<size_t>(anchor) * features + feature];
}

[[maybe_unused]] std::vector<Detection> decode_yolo(const ncnn::Mat& out, const TensorMeta& meta, float conf_thr) {
    int anchors = 0;
    int features = 0;
    bool feature_major = true;

    if (out.dims == 2 || (out.dims == 3 && out.c == 1)) {
        if (out.h >= 5 && out.w >= out.h) {
            anchors = out.w;
            features = out.h;
            feature_major = true;
        } else if (out.w >= 5 && out.h > out.w) {
            anchors = out.h;
            features = out.w;
            feature_major = false;
        }
    }

    if (anchors <= 0 || features < 5) {
        throw std::runtime_error("unsupported YOLO output shape");
    }

    const int classes = features - 4;
    std::vector<Detection> detections;
    detections.reserve(512);
    for (int i = 0; i < anchors; ++i) {
        int class_id = 0;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < classes; ++c) {
            const float score = yolo_value(out, i, 4 + c, anchors, features, feature_major);
            if (score > best_score) {
                best_score = score;
                class_id = c;
            }
        }
        if (best_score < conf_thr) {
            continue;
        }

        const float cx = yolo_value(out, i, 0, anchors, features, feature_major);
        const float cy = yolo_value(out, i, 1, anchors, features, feature_major);
        const float bw = yolo_value(out, i, 2, anchors, features, feature_major);
        const float bh = yolo_value(out, i, 3, anchors, features, feature_major);

        Detection det;
        det.x1 = (cx - bw * 0.5f - meta.pad_x) / meta.gain;
        det.y1 = (cy - bh * 0.5f - meta.pad_y) / meta.gain;
        det.x2 = (cx + bw * 0.5f - meta.pad_x) / meta.gain;
        det.y2 = (cy + bh * 0.5f - meta.pad_y) / meta.gain;
        det.x1 = clampf(det.x1, 0.0f, static_cast<float>(meta.orig_w - 1));
        det.x2 = clampf(det.x2, 0.0f, static_cast<float>(meta.orig_w - 1));
        det.y1 = clampf(det.y1, 0.0f, static_cast<float>(meta.orig_h - 1));
        det.y2 = clampf(det.y2, 0.0f, static_cast<float>(meta.orig_h - 1));
        det.score = best_score;
        det.class_id = class_id;
        detections.push_back(det);
    }
    return detections;
}

float box_iou(const Detection& a, const Detection& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-7f);
}

[[maybe_unused]] std::vector<int> nms_class_agnostic(const std::vector<Detection>& detections, float iou_thr, int max_keep) {
    std::vector<int> order(detections.size());
    for (size_t i = 0; i < detections.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return detections[a].score > detections[b].score;
    });

    std::vector<unsigned char> suppressed(detections.size(), 0);
    std::vector<int> keep;
    keep.reserve(max_keep > 0 ? static_cast<size_t>(max_keep) : detections.size());
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int i = order[oi];
        if (suppressed[i]) {
            continue;
        }
        keep.push_back(i);
        if (max_keep > 0 && static_cast<int>(keep.size()) >= max_keep) {
            break;
        }
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const int j = order[oj];
            if (!suppressed[j] && box_iou(detections[i], detections[j]) > iou_thr) {
                suppressed[j] = 1;
            }
        }
    }
    return keep;
}

std::string json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char ch : value) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else if (ch == '\t') {
            out += "\\t";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

void print_stats_json(const char* name, const Stats& s, bool comma) {
    std::cout << "    \"" << name << "\": {"
              << "\"mean_ms\": " << s.mean << ", "
              << "\"p50_ms\": " << s.p50 << ", "
              << "\"p95_ms\": " << s.p95 << ", "
              << "\"min_ms\": " << s.min << ", "
              << "\"max_ms\": " << s.max << "}";
    if (comma) {
        std::cout << ",";
    }
    std::cout << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = arg_value(argc, argv, "--param", "");
    const std::string bin_path = arg_value(argc, argv, "--bin", "");
    const std::string input_bin = arg_value(argc, argv, "--input-bin", "");
    const std::string meta_json = arg_value(argc, argv, "--meta-json", "");
    const std::string output_name_arg = arg_value(argc, argv, "--output", "");
    const std::string output_profile_arg = arg_value(argc, argv, "--output-profile", "out0_baseline");
    const std::string perlevel_box_outputs_arg = arg_value(argc, argv, "--perlevel-box-outputs", "300,326,352");
    const std::string perlevel_cls_outputs_arg = arg_value(argc, argv, "--perlevel-cls-outputs", "301,327,353");
    const std::string perlevel_strides_arg = arg_value(argc, argv, "--perlevel-strides", "8,16,32");
    const std::string perlevel_rp_ranges_arg = arg_value(argc, argv, "--perlevel-rp-ranges", "");
    const std::string dfl_layout_arg = arg_value(argc, argv, "--dfl-layout", "coord_bin");
    const std::string dfl_centers_arg = arg_value(argc, argv, "--dfl-centers", "");
    const std::string precision_arg = arg_value(argc, argv, "--precision", "default");
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int warmup = int_arg(argc, argv, "--warmup", 2);
    const int runs = int_arg(argc, argv, "--runs", 3);
    const int packing = int_arg(argc, argv, "--packing", 1);
    const int max_keep = int_arg(argc, argv, "--max-keep", 300);
    const int dfl_regmax = int_arg(argc, argv, "--dfl-regmax", 0);
    const float dfl_rp_range = float_arg(argc, argv, "--dfl-rp-range", 0.0f);
    const float conf_thr = float_arg(argc, argv, "--conf", 0.25f);
    const float iou_thr = float_arg(argc, argv, "--iou", 0.45f);

    if (param_path.empty() || bin_path.empty() || input_bin.empty()) {
        std::cerr << "Usage: ncnn_tensor_e2e --param model.param --bin model.bin --input-bin tensors.bin "
                  << "[--meta-json tensors.json --output out0 --output-profile out0_baseline|tail301_fast "
                  << "|perlevel_tail_fast --perlevel-box-outputs 300,326,352 "
                  << "--perlevel-cls-outputs 301,327,353 --perlevel-strides 8,16,32 "
                  << "--perlevel-rp-ranges 0,15,15 "
                  << "--input-size 640 --threads 8 --packing 1 --warmup 2 --runs 3 "
                  << "--precision default|fp32 "
                  << "--conf 0.25 --iou 0.45 --max-keep 300 --dfl-layout coord_bin "
                  << "--dfl-regmax 0 --dfl-rp-range 0 --dfl-centers \"\"]\n";
        return 2;
    }
    if (precision_arg != "default" && precision_arg != "fp32") {
        std::cerr << "--precision must be default or fp32\n";
        return 2;
    }

    phytium::OutputProfile output_profile;
    phytium::DflLayout dfl_layout;
    phytium::DflDecodeConfig dfl_config;
    std::vector<std::string> perlevel_box_outputs;
    std::vector<std::string> perlevel_cls_outputs;
    std::vector<int> perlevel_strides;
    std::vector<float> perlevel_rp_ranges;
    std::vector<phytium::DflDecodeConfig> perlevel_dfl_configs;
    try {
        output_profile = phytium::parse_output_profile(output_profile_arg);
        dfl_layout = phytium::parse_dfl_layout(dfl_layout_arg);
        dfl_config = phytium::make_dfl_decode_config(dfl_layout, dfl_regmax, dfl_rp_range, dfl_centers_arg);
        perlevel_box_outputs = split_csv_string(perlevel_box_outputs_arg);
        perlevel_cls_outputs = split_csv_string(perlevel_cls_outputs_arg);
        perlevel_strides = split_csv_int(perlevel_strides_arg);
        perlevel_rp_ranges = split_csv_float(perlevel_rp_ranges_arg);
        if (output_profile == phytium::OutputProfile::PerLevelTailFast &&
            (perlevel_box_outputs.size() != perlevel_cls_outputs.size() ||
             perlevel_box_outputs.size() != perlevel_strides.size() ||
             perlevel_box_outputs.empty())) {
            throw std::runtime_error("perlevel_tail_fast requires matched --perlevel-box-outputs, --perlevel-cls-outputs, and --perlevel-strides");
        }
        perlevel_dfl_configs = make_perlevel_dfl_configs(dfl_config, perlevel_rp_ranges, perlevel_box_outputs.size());
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 2;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    if (precision_arg == "fp32") {
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_bf16_storage = false;
    }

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
    const char* output_name = output_name_arg.empty()
        ? phytium::output_blob_for_profile(output_profile, "")
        : phytium::output_blob_for_profile(output_profile, output_name_arg.c_str());

    std::vector<ncnn::Mat> inputs;
    std::vector<phytium::TensorMeta> metas;
    try {
        inputs = read_input_tensors(input_bin, input_size);
        metas = read_meta_json(meta_json, inputs.size(), input_size);
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 6;
    }
    if (inputs.empty()) {
        std::cerr << "no input tensors\n";
        return 7;
    }

    ncnn::Mat output;
    for (int i = 0; i < warmup; ++i) {
        ncnn::Extractor ex = net.create_extractor();
        ex.input(input_names[0], inputs[static_cast<size_t>(i) % inputs.size()]);
        if (output_profile == phytium::OutputProfile::PerLevelTailFast) {
            for (const std::string& name : perlevel_box_outputs) {
                ex.extract(name.c_str(), output);
            }
            for (const std::string& name : perlevel_cls_outputs) {
                ex.extract(name.c_str(), output);
            }
        } else {
            ex.extract(output_name, output);
        }
    }

    std::vector<double> inference_ms;
    std::vector<double> decode_ms;
    std::vector<double> nms_ms;
    std::vector<double> postprocess_ms;
    std::vector<double> total_ms;
    std::vector<double> candidate_counts;
    std::vector<double> keep_counts;
    const size_t measurements = static_cast<size_t>(runs) * inputs.size();
    inference_ms.reserve(measurements);
    decode_ms.reserve(measurements);
    nms_ms.reserve(measurements);
    postprocess_ms.reserve(measurements);
    total_ms.reserve(measurements);
    candidate_counts.reserve(measurements);
    keep_counts.reserve(measurements);

    try {
        for (int r = 0; r < runs; ++r) {
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto t0 = std::chrono::high_resolution_clock::now();
                ncnn::Extractor ex = net.create_extractor();
                ex.input(input_names[0], inputs[i]);
                int ret = 0;
                std::vector<ncnn::Mat> perlevel_boxes;
                std::vector<ncnn::Mat> perlevel_cls;
                if (output_profile == phytium::OutputProfile::PerLevelTailFast) {
                    perlevel_boxes.resize(perlevel_box_outputs.size());
                    perlevel_cls.resize(perlevel_cls_outputs.size());
                    for (size_t level = 0; level < perlevel_box_outputs.size(); ++level) {
                        ret = ex.extract(perlevel_box_outputs[level].c_str(), perlevel_boxes[level]);
                        if (ret != 0) {
                            break;
                        }
                    }
                    if (ret == 0) {
                        for (size_t level = 0; level < perlevel_cls_outputs.size(); ++level) {
                            ret = ex.extract(perlevel_cls_outputs[level].c_str(), perlevel_cls[level]);
                            if (ret != 0) {
                                break;
                            }
                        }
                    }
                    if (!perlevel_boxes.empty()) {
                        output = perlevel_boxes[0];
                    }
                } else {
                    ret = ex.extract(output_name, output);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                if (ret != 0) {
                    std::cerr << "extract failed: " << ret << "\n";
                    return 8;
                }

                std::vector<phytium::Detection> detections;
                if (output_profile == phytium::OutputProfile::Tail301Fast) {
                    detections = phytium::decode_tail301(output, metas[i], input_size, dfl_config, conf_thr);
                } else if (output_profile == phytium::OutputProfile::PerLevelTailFast) {
                    detections = phytium::decode_perlevel_tail(perlevel_boxes, perlevel_cls, metas[i], perlevel_strides, perlevel_dfl_configs, conf_thr);
                } else {
                    detections = phytium::decode_out0(output, metas[i], conf_thr);
                }
                auto t2 = std::chrono::high_resolution_clock::now();
                std::vector<int> keep = phytium::nms_indices(detections, iou_thr, max_keep);
                auto t3 = std::chrono::high_resolution_clock::now();

                const double infer = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const double dec = std::chrono::duration<double, std::milli>(t2 - t1).count();
                const double nms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                inference_ms.push_back(infer);
                decode_ms.push_back(dec);
                nms_ms.push_back(nms);
                postprocess_ms.push_back(dec + nms);
                total_ms.push_back(infer + dec + nms);
                candidate_counts.push_back(static_cast<double>(detections.size()));
                keep_counts.push_back(static_cast<double>(keep.size()));
            }
        }
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 9;
    }

    const Stats infer_s = summarize(inference_ms);
    const Stats decode_s = summarize(decode_ms);
    const Stats nms_s = summarize(nms_ms);
    const Stats post_s = summarize(postprocess_ms);
    const Stats total_s = summarize(total_ms);
    const Stats candidate_s = summarize(candidate_counts);
    const Stats keep_s = summarize(keep_counts);
    phytium::DflDecodeConfig effective_dfl = dfl_config;
    if (output_profile == phytium::OutputProfile::Tail301Fast && output.dims == 2) {
        try {
            effective_dfl = phytium::resolve_dfl_decode_config(dfl_config, output.h);
        } catch (const std::exception&) {
        }
    } else if (output_profile == phytium::OutputProfile::PerLevelTailFast && output.dims == 2) {
        try {
            effective_dfl = phytium::resolve_dfl_decode_config(dfl_config, output.h + 80);
        } catch (const std::exception&) {
        }
    }

    std::cout << "{\n"
              << "  \"param\": \"" << json_escape(param_path) << "\",\n"
              << "  \"bin\": \"" << json_escape(bin_path) << "\",\n"
              << "  \"input_bin\": \"" << json_escape(input_bin) << "\",\n"
              << "  \"meta_json\": \"" << json_escape(meta_json) << "\",\n"
              << "  \"input\": \"" << json_escape(input_names[0]) << "\",\n"
              << "  \"output\": \"" << json_escape(output_name) << "\",\n"
              << "  \"output_profile\": \"" << phytium::output_profile_name(output_profile) << "\",\n"
              << "  \"perlevel_box_outputs\": \"" << json_escape(perlevel_box_outputs_arg) << "\",\n"
              << "  \"perlevel_cls_outputs\": \"" << json_escape(perlevel_cls_outputs_arg) << "\",\n"
              << "  \"perlevel_strides\": \"" << json_escape(perlevel_strides_arg) << "\",\n"
              << "  \"perlevel_rp_ranges\": \"" << json_escape(perlevel_rp_ranges_arg) << "\",\n"
              << "  \"dfl_layout\": \"" << phytium::dfl_layout_name(dfl_layout) << "\",\n"
              << "  \"dfl_regmax_requested\": " << dfl_regmax << ",\n"
              << "  \"dfl_rp_range\": " << dfl_rp_range << ",\n"
              << "  \"dfl_centers_arg\": \"" << json_escape(dfl_centers_arg) << "\",\n"
              << "  \"dfl_effective_regmax\": " << effective_dfl.regmax << ",\n"
              << "  \"dfl_effective_centers\": " << phytium::dfl_centers_json(effective_dfl) << ",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"input_samples\": " << inputs.size() << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
              << "  \"precision\": \"" << precision_arg << "\",\n"
              << "  \"ncnn_options\": {"
              << "\"use_fp16_packed\": " << (net.opt.use_fp16_packed ? "true" : "false") << ", "
              << "\"use_fp16_storage\": " << (net.opt.use_fp16_storage ? "true" : "false") << ", "
              << "\"use_fp16_arithmetic\": " << (net.opt.use_fp16_arithmetic ? "true" : "false") << ", "
              << "\"use_bf16_storage\": " << (net.opt.use_bf16_storage ? "true" : "false") << "},\n"
              << "  \"warmup\": " << warmup << ",\n"
              << "  \"runs\": " << runs << ",\n"
              << "  \"measurements\": " << total_ms.size() << ",\n"
              << "  \"conf\": " << conf_thr << ",\n"
              << "  \"iou\": " << iou_thr << ",\n"
              << "  \"max_keep\": " << max_keep << ",\n"
              << "  \"output_shape\": [" << output.w << ", " << output.h << ", " << output.c << ", " << output.dims << "],\n"
              << "  \"timing\": {\n";
    print_stats_json("inference", infer_s, true);
    print_stats_json("decode", decode_s, true);
    print_stats_json("nms", nms_s, true);
    print_stats_json("postprocess", post_s, true);
    print_stats_json("total", total_s, false);
    std::cout << "  },\n"
              << "  \"mean_candidates\": " << candidate_s.mean << ",\n"
              << "  \"p95_candidates\": " << candidate_s.p95 << ",\n"
              << "  \"mean_kept\": " << keep_s.mean << ",\n"
              << "  \"p95_kept\": " << keep_s.p95 << ",\n"
              << "  \"fps_mean\": " << (total_s.mean > 0.0 ? 1000.0 / total_s.mean : 0.0) << "\n"
              << "}\n";
    return 0;
}
