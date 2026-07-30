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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kTensorMagic = 0x4E54454Eu;

struct TensorMeta {
    int image_id = -1;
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

struct Anchor {
    float x = 0.0f;
    float y = 0.0f;
    float stride = 8.0f;
};

std::string arg_value(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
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

class TensorReader {
public:
    TensorReader(const std::string& path, int expected_size) : file_(path, std::ios::binary), path_(path) {
        if (!file_) throw std::runtime_error("failed to open input tensor file: " + path);
        uint32_t magic = 0;
        if (!read_value(file_, magic) || !read_value(file_, count_) || !read_value(file_, w_) || !read_value(file_, h_) ||
            !read_value(file_, c_) || magic != kTensorMagic) {
            throw std::runtime_error("invalid input tensor file");
        }
        if (w_ != static_cast<uint32_t>(expected_size) || h_ != static_cast<uint32_t>(expected_size) || c_ != 3u) {
            throw std::runtime_error("input tensor shape mismatch");
        }
        values_ = static_cast<size_t>(w_) * h_ * c_;
    }

    size_t count() const {
        return count_;
    }

    bool read_next(ncnn::Mat& mat) {
        if (index_ >= count_) return false;
        mat = ncnn::Mat(static_cast<int>(w_), static_cast<int>(h_), static_cast<int>(c_));
        file_.read(reinterpret_cast<char*>(static_cast<float*>(mat)), static_cast<std::streamsize>(values_ * sizeof(float)));
        if (!file_) throw std::runtime_error("truncated input tensor file: " + path_);
        ++index_;
        return true;
    }

private:
    std::ifstream file_;
    std::string path_;
    uint32_t count_ = 0;
    uint32_t w_ = 0;
    uint32_t h_ = 0;
    uint32_t c_ = 0;
    uint32_t index_ = 0;
    size_t values_ = 0;
};

bool extract_number(const std::string& obj, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && std::strchr(" \t\r\n", obj[p])) ++p;
    char* end = nullptr;
    out = std::strtod(obj.c_str() + p, &end);
    return end != obj.c_str() + p;
}

std::vector<phytium::TensorMeta> read_meta_json(const std::string& path, size_t count, int input_size) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("failed to open meta json: " + path);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<phytium::TensorMeta> metas;
    size_t rows = text.find("\"rows\"");
    size_t p = rows == std::string::npos ? std::string::npos : text.find('{', rows);
    while (p != std::string::npos && metas.size() < count) {
        size_t q = text.find('}', p + 1);
        if (q == std::string::npos) break;
        const std::string obj = text.substr(p, q - p + 1);
        phytium::TensorMeta meta;
        meta.image_id = static_cast<int>(metas.size());
        meta.orig_h = input_size;
        meta.orig_w = input_size;
        double v = 0.0;
        if (extract_number(obj, "image_id", v)) meta.image_id = static_cast<int>(v);
        if (extract_number(obj, "orig_h", v)) meta.orig_h = static_cast<int>(v);
        if (extract_number(obj, "orig_w", v)) meta.orig_w = static_cast<int>(v);
        if (extract_number(obj, "gain", v)) meta.gain = static_cast<float>(v);
        if (extract_number(obj, "pad_x", v)) meta.pad_x = static_cast<float>(v);
        if (extract_number(obj, "pad_y", v)) meta.pad_y = static_cast<float>(v);
        metas.push_back(meta);
        p = text.find('{', q + 1);
    }
    while (metas.size() < count) {
        phytium::TensorMeta meta;
        meta.image_id = static_cast<int>(metas.size());
        meta.orig_h = input_size;
        meta.orig_w = input_size;
        metas.push_back(meta);
    }
    return metas;
}

float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float mat_feature(const ncnn::Mat& mat, int anchor, int feature) {
    const float* ptr = static_cast<const float*>(mat);
    return ptr[static_cast<size_t>(feature) * mat.w + anchor];
}

Anchor anchor_at(int anchor, int input_size) {
    const int s0 = input_size / 8;
    const int s1 = input_size / 16;
    const int s2 = input_size / 32;
    const int n0 = s0 * s0;
    const int n1 = s1 * s1;
    int side = s0;
    int local = anchor;
    float stride = 8.0f;
    if (anchor >= n0 + n1) {
        side = s2;
        local = anchor - n0 - n1;
        stride = 32.0f;
    } else if (anchor >= n0) {
        side = s1;
        local = anchor - n0;
        stride = 16.0f;
    }
    const int gy = local / side;
    const int gx = local - gy * side;
    return {gx + 0.5f, gy + 0.5f, stride};
}

float dfl_value(const ncnn::Mat& tail, int anchor, int coord) {
    float logits[16];
    float maxv = -std::numeric_limits<float>::infinity();
    for (int b = 0; b < 16; ++b) {
        logits[b] = mat_feature(tail, anchor, coord * 16 + b);
        maxv = std::max(maxv, logits[b]);
    }
    float sum = 0.0f;
    float weighted = 0.0f;
    for (int b = 0; b < 16; ++b) {
        const float e = std::exp(logits[b] - maxv);
        sum += e;
        weighted += static_cast<float>(b) * e;
    }
    return weighted / std::max(sum, 1e-12f);
}

void decode_box_from_tail(const ncnn::Mat& tail, int anchor, int input_size, float box[4]) {
    const float l = dfl_value(tail, anchor, 0);
    const float t = dfl_value(tail, anchor, 1);
    const float r = dfl_value(tail, anchor, 2);
    const float b = dfl_value(tail, anchor, 3);
    const Anchor a = anchor_at(anchor, input_size);
    box[0] = (a.x + (r - l) * 0.5f) * a.stride;
    box[1] = (a.y + (b - t) * 0.5f) * a.stride;
    box[2] = (l + r) * a.stride;
    box[3] = (t + b) * a.stride;
}

Detection scale_detection(float cx, float cy, float bw, float bh, float score, int class_id, const TensorMeta& meta) {
    Detection det;
    det.x1 = clampf((cx - bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
    det.y1 = clampf((cy - bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
    det.x2 = clampf((cx + bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
    det.y2 = clampf((cy + bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
    det.score = score;
    det.class_id = class_id;
    return det;
}

[[maybe_unused]] std::vector<Detection> decode_out0(const ncnn::Mat& out, const TensorMeta& meta, float conf_thr) {
    std::vector<Detection> detections;
    const int anchors = out.w;
    const int features = out.h;
    for (int a = 0; a < anchors; ++a) {
        int class_id = 0;
        float best = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < features - 4; ++c) {
            const float score = mat_feature(out, a, 4 + c);
            if (score > best) {
                best = score;
                class_id = c;
            }
        }
        if (best < conf_thr) continue;
        detections.push_back(
            scale_detection(
                mat_feature(out, a, 0),
                mat_feature(out, a, 1),
                mat_feature(out, a, 2),
                mat_feature(out, a, 3),
                best,
                class_id,
                meta
            )
        );
    }
    return detections;
}

[[maybe_unused]] std::vector<Detection> decode_fast301(const ncnn::Mat& tail, const TensorMeta& meta, int input_size, float conf_thr) {
    std::vector<Detection> detections;
    const int anchors = tail.w;
    const float logit_thr = std::log(conf_thr / std::max(1.0f - conf_thr, 1e-6f));
    for (int a = 0; a < anchors; ++a) {
        int class_id = 0;
        float best_logit = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < 80; ++c) {
            const float logit = mat_feature(tail, a, 64 + c);
            if (logit > best_logit) {
                best_logit = logit;
                class_id = c;
            }
        }
        if (best_logit < logit_thr) continue;
        float box[4];
        decode_box_from_tail(tail, a, input_size, box);
        detections.push_back(scale_detection(box[0], box[1], box[2], box[3], sigmoid(best_logit), class_id, meta));
    }
    return detections;
}

float iou(const Detection& a, const Detection& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-7f);
}

[[maybe_unused]] std::vector<Detection> nms(const std::vector<Detection>& detections, float iou_thr, int max_keep) {
    std::vector<int> order(detections.size());
    for (size_t i = 0; i < detections.size(); ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return detections[a].score > detections[b].score; });
    std::vector<unsigned char> suppressed(detections.size(), 0);
    std::vector<Detection> keep;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int i = order[oi];
        if (suppressed[i]) continue;
        keep.push_back(detections[i]);
        if (max_keep > 0 && static_cast<int>(keep.size()) >= max_keep) break;
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const int j = order[oj];
            if (!suppressed[j] && iou(detections[i], detections[j]) > iou_thr) suppressed[j] = 1;
        }
    }
    return keep;
}

std::string json_escape(const std::string& value) {
    std::string out;
    for (char ch : value) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch == '\n') {
            out += "\\n";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

void write_detections(std::ostream& os, const std::vector<phytium::Detection>& detections) {
    os << "[";
    for (size_t i = 0; i < detections.size(); ++i) {
        const phytium::Detection& d = detections[i];
        if (i) os << ",";
        os << "{\"xyxy\":[" << d.x1 << "," << d.y1 << "," << d.x2 << "," << d.y2 << "],"
           << "\"score\":" << d.score << ",\"class_id\":" << d.class_id << "}";
    }
    os << "]";
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = arg_value(argc, argv, "--param", "");
    const std::string bin_path = arg_value(argc, argv, "--bin", "");
    const std::string input_bin = arg_value(argc, argv, "--input-bin", "");
    const std::string meta_json = arg_value(argc, argv, "--meta-json", "");
    const std::string out_json = arg_value(argc, argv, "--json", "results/json/r4_tail_decode_predict.json");
    const std::string fast_profile_arg = arg_value(argc, argv, "--fast-profile", "tail301_fast");
    const std::string tail_output_arg = arg_value(argc, argv, "--tail-output", "301");
    const std::string perlevel_box_outputs_arg = arg_value(argc, argv, "--perlevel-box-outputs", "300,326,352");
    const std::string perlevel_cls_outputs_arg = arg_value(argc, argv, "--perlevel-cls-outputs", "301,327,353");
    const std::string perlevel_strides_arg = arg_value(argc, argv, "--perlevel-strides", "8,16,32");
    const std::string perlevel_rp_ranges_arg = arg_value(argc, argv, "--perlevel-rp-ranges", "");
    const std::string dfl_layout_arg = arg_value(argc, argv, "--dfl-layout", "coord_bin");
    const std::string dfl_centers_arg = arg_value(argc, argv, "--dfl-centers", "");
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int packing = int_arg(argc, argv, "--packing", 1);
    const int warmup = int_arg(argc, argv, "--warmup", 1);
    const int max_keep = int_arg(argc, argv, "--max-keep", 300);
    const int dfl_regmax = int_arg(argc, argv, "--dfl-regmax", 0);
    const float dfl_rp_range = float_arg(argc, argv, "--dfl-rp-range", 0.0f);
    const float conf_thr = float_arg(argc, argv, "--conf", 0.001f);
    const float iou_thr = float_arg(argc, argv, "--iou", 0.70f);

    if (param_path.empty() || bin_path.empty() || input_bin.empty() || meta_json.empty()) {
        std::cerr << "Usage: ncnn_tail_decode_predict --param model.param --bin model.bin --input-bin tensors.bin "
                  << "--meta-json tensors.json --json predictions.json [--input-size 640 --conf 0.001 --iou 0.70 "
                  << "--fast-profile tail301_fast|perlevel_tail_fast --tail-output 301 "
                  << "--perlevel-box-outputs 300,326,352 --perlevel-cls-outputs 301,327,353 "
                  << "--perlevel-strides 8,16,32 --perlevel-rp-ranges 0,15,15 "
                  << "--dfl-layout coord_bin --dfl-regmax 0 "
                  << "--dfl-rp-range 0 --dfl-centers \"\"]\n";
        return 2;
    }

    try {
        const phytium::OutputProfile fast_profile = phytium::parse_output_profile(fast_profile_arg);
        const phytium::DflLayout dfl_layout = phytium::parse_dfl_layout(dfl_layout_arg);
        const phytium::DflDecodeConfig dfl_config =
            phytium::make_dfl_decode_config(dfl_layout, dfl_regmax, dfl_rp_range, dfl_centers_arg);
        const std::vector<std::string> perlevel_box_outputs = split_csv_string(perlevel_box_outputs_arg);
        const std::vector<std::string> perlevel_cls_outputs = split_csv_string(perlevel_cls_outputs_arg);
        const std::vector<int> perlevel_strides = split_csv_int(perlevel_strides_arg);
        const std::vector<float> perlevel_rp_ranges = split_csv_float(perlevel_rp_ranges_arg);
        const std::vector<phytium::DflDecodeConfig> perlevel_dfl_configs =
            make_perlevel_dfl_configs(dfl_config, perlevel_rp_ranges, perlevel_box_outputs.size());
        if (fast_profile == phytium::OutputProfile::PerLevelTailFast &&
            (perlevel_box_outputs.size() != perlevel_cls_outputs.size() ||
             perlevel_box_outputs.size() != perlevel_strides.size() ||
             perlevel_box_outputs.empty())) {
            throw std::runtime_error("perlevel_tail_fast requires matched box, cls, and stride lists");
        }
        ncnn::Net net;
        net.opt.use_vulkan_compute = false;
        net.opt.num_threads = threads;
        net.opt.use_packing_layout = packing != 0;
        if (net.load_param(param_path.c_str()) != 0) throw std::runtime_error("failed to load param: " + param_path);
        if (net.load_model(bin_path.c_str()) != 0) throw std::runtime_error("failed to load bin: " + bin_path);
        const std::vector<const char*>& input_names = net.input_names();
        if (input_names.empty()) throw std::runtime_error("empty input names");
        TensorReader warmup_reader(input_bin, input_size);
        const size_t image_count = warmup_reader.count();
        std::vector<phytium::TensorMeta> metas = read_meta_json(meta_json, image_count, input_size);
        ncnn::Mat out0, tail;
        ncnn::Mat warmup_input;
        if (image_count > 0 && warmup_reader.read_next(warmup_input)) {
            for (int i = 0; i < warmup; ++i) {
                ncnn::Extractor ex = net.create_extractor();
                ex.input(input_names[0], warmup_input);
                ex.extract("out0", out0);
                ncnn::Extractor ex2 = net.create_extractor();
                ex2.input(input_names[0], warmup_input);
                if (fast_profile == phytium::OutputProfile::PerLevelTailFast) {
                    for (const std::string& name : perlevel_box_outputs) {
                        ex2.extract(name.c_str(), tail);
                    }
                    for (const std::string& name : perlevel_cls_outputs) {
                        ex2.extract(name.c_str(), tail);
                    }
                } else {
                    ex2.extract(tail_output_arg.c_str(), tail);
                }
            }
        }
        phytium::DflDecodeConfig effective_dfl = dfl_config;
        if (fast_profile == phytium::OutputProfile::Tail301Fast && tail.dims == 2) {
            effective_dfl = phytium::resolve_dfl_decode_config(dfl_config, tail.h);
        } else if (fast_profile == phytium::OutputProfile::PerLevelTailFast && dfl_regmax > 0) {
            effective_dfl = phytium::resolve_dfl_decode_config(dfl_config, dfl_regmax * 4 + 80);
        }

        std::ofstream out(out_json);
        if (!out) throw std::runtime_error("failed to open output json: " + out_json);
        out << "{\n"
            << "  \"param\": \"" << json_escape(param_path) << "\",\n"
            << "  \"bin\": \"" << json_escape(bin_path) << "\",\n"
            << "  \"input_bin\": \"" << json_escape(input_bin) << "\",\n"
            << "  \"meta_json\": \"" << json_escape(meta_json) << "\",\n"
            << "  \"input_size\": " << input_size << ",\n"
            << "  \"images\": " << image_count << ",\n"
            << "  \"fast_profile\": \"" << phytium::output_profile_name(fast_profile) << "\",\n"
            << "  \"tail_output\": \"" << json_escape(tail_output_arg) << "\",\n"
            << "  \"perlevel_box_outputs\": \"" << json_escape(perlevel_box_outputs_arg) << "\",\n"
            << "  \"perlevel_cls_outputs\": \"" << json_escape(perlevel_cls_outputs_arg) << "\",\n"
            << "  \"perlevel_strides\": \"" << json_escape(perlevel_strides_arg) << "\",\n"
            << "  \"perlevel_rp_ranges\": \"" << json_escape(perlevel_rp_ranges_arg) << "\",\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
            << "  \"dfl_layout\": \"" << phytium::dfl_layout_name(dfl_layout) << "\",\n"
            << "  \"dfl_regmax_requested\": " << dfl_regmax << ",\n"
            << "  \"dfl_rp_range\": " << dfl_rp_range << ",\n"
            << "  \"dfl_centers_arg\": \"" << json_escape(dfl_centers_arg) << "\",\n"
            << "  \"dfl_effective_regmax\": " << effective_dfl.regmax << ",\n"
            << "  \"dfl_effective_centers\": " << phytium::dfl_centers_json(effective_dfl) << ",\n"
            << "  \"conf\": " << conf_thr << ",\n"
            << "  \"iou\": " << iou_thr << ",\n"
            << "  \"max_keep\": " << max_keep << ",\n"
            << "  \"stream_input\": true,\n"
            << "  \"stream_output\": true,\n"
            << "  \"rows\": [\n";

        TensorReader reader(input_bin, input_size);
        double baseline_ms = 0.0;
        double fast_ms = 0.0;
        size_t baseline_count = 0;
        size_t fast_count = 0;
        for (size_t i = 0; i < image_count; ++i) {
            ncnn::Mat input;
            if (!reader.read_next(input)) throw std::runtime_error("unexpected end of tensor stream");
            const phytium::TensorMeta& meta = metas[i];
            auto b0 = std::chrono::high_resolution_clock::now();
            ncnn::Extractor ex = net.create_extractor();
            ex.input(input_names[0], input);
            if (ex.extract("out0", out0) != 0) throw std::runtime_error("extract out0 failed");
            std::vector<phytium::Detection> baseline =
                phytium::nms_detections(phytium::decode_out0(out0, meta, conf_thr), iou_thr, max_keep);
            auto b1 = std::chrono::high_resolution_clock::now();

            auto f0 = std::chrono::high_resolution_clock::now();
            ncnn::Extractor ex2 = net.create_extractor();
            ex2.input(input_names[0], input);
            std::vector<phytium::Detection> fast_raw;
            if (fast_profile == phytium::OutputProfile::PerLevelTailFast) {
                std::vector<ncnn::Mat> boxes(perlevel_box_outputs.size());
                std::vector<ncnn::Mat> clss(perlevel_cls_outputs.size());
                for (size_t level = 0; level < perlevel_box_outputs.size(); ++level) {
                    if (ex2.extract(perlevel_box_outputs[level].c_str(), boxes[level]) != 0) {
                        throw std::runtime_error("extract per-level box failed: " + perlevel_box_outputs[level]);
                    }
                }
                for (size_t level = 0; level < perlevel_cls_outputs.size(); ++level) {
                    if (ex2.extract(perlevel_cls_outputs[level].c_str(), clss[level]) != 0) {
                        throw std::runtime_error("extract per-level cls failed: " + perlevel_cls_outputs[level]);
                    }
                }
                fast_raw = phytium::decode_perlevel_tail(boxes, clss, meta, perlevel_strides, perlevel_dfl_configs, conf_thr);
            } else {
                if (ex2.extract(tail_output_arg.c_str(), tail) != 0) {
                    throw std::runtime_error("extract tail failed: " + tail_output_arg);
                }
                fast_raw = phytium::decode_tail301(tail, meta, input_size, dfl_config, conf_thr);
            }
            std::vector<phytium::Detection> fast = phytium::nms_detections(fast_raw, iou_thr, max_keep);
            auto f1 = std::chrono::high_resolution_clock::now();

            baseline_ms += std::chrono::duration<double, std::milli>(b1 - b0).count();
            fast_ms += std::chrono::duration<double, std::milli>(f1 - f0).count();
            baseline_count += baseline.size();
            fast_count += fast.size();

            if (i) out << ",\n";
            out << "    {\"index\":" << i << ",\"image_id\":" << meta.image_id << ",\"baseline\":";
            write_detections(out, baseline);
            out << ",\"fast\":";
            write_detections(out, fast);
            out << "}";
            if ((i + 1) % 50 == 0) {
                std::cerr << "predicted " << (i + 1) << "/" << image_count << "\n";
            }
        }

        out << "\n  ],\n"
            << "  \"baseline_mean_ms\": " << (image_count == 0 ? 0.0 : baseline_ms / image_count) << ",\n"
            << "  \"fast_mean_ms\": " << (image_count == 0 ? 0.0 : fast_ms / image_count) << ",\n"
            << "  \"baseline_prediction_count\": " << baseline_count << ",\n"
            << "  \"fast_prediction_count\": " << fast_count << "\n"
            << "}\n";
        std::cout << "prediction json: " << out_json << "\n";
        std::cout << "images: " << image_count << "\n";
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
    return 0;
}

