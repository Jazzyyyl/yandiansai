#include "net.h"
#include "yolo_tail_decode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef PHYT_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PHYTIUM_HAS_NEON 1
#else
#define PHYTIUM_HAS_NEON 0
#endif

namespace {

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

struct ResizePlan {
    phytium::TensorMeta meta;
    int new_w = 0;
    int new_h = 0;
    int left = 0;
    int top = 0;
    std::vector<int> x0;
    std::vector<int> x1;
    std::vector<float> wx;
    std::vector<float> wx0;
    std::vector<size_t> x0_bytes;
    std::vector<size_t> x1_bytes;
    std::vector<int> y0;
    std::vector<int> y1;
    std::vector<float> wy;
    std::vector<float> wy0;
    std::vector<size_t> y0_bytes;
    std::vector<size_t> y1_bytes;
    std::vector<size_t> src00;
    std::vector<size_t> src01;
    std::vector<size_t> src10;
    std::vector<size_t> src11;
    std::vector<float> w00;
    std::vector<float> w01;
    std::vector<float> w10;
    std::vector<float> w11;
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

double double_arg(int argc, char** argv, const char* key, double fallback) {
    return std::strtod(arg_value(argc, argv, key, std::to_string(fallback).c_str()).c_str(), nullptr);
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

std::string shell_quote(const std::string& value) {
    std::string out = "'";
    for (char ch : value) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('\'');
    return out;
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

float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

ResizePlan build_resize_plan(int width, int height, int input_size) {
    ResizePlan plan;
    plan.meta.orig_w = width;
    plan.meta.orig_h = height;
    plan.meta.gain = std::min(static_cast<float>(input_size) / static_cast<float>(height),
                              static_cast<float>(input_size) / static_cast<float>(width));
    plan.new_w = static_cast<int>(std::round(width * plan.meta.gain));
    plan.new_h = static_cast<int>(std::round(height * plan.meta.gain));
    plan.meta.pad_x = (input_size - plan.new_w) / 2.0f;
    plan.meta.pad_y = (input_size - plan.new_h) / 2.0f;
    plan.left = static_cast<int>(std::round(plan.meta.pad_x - 0.1f));
    plan.top = static_cast<int>(std::round(plan.meta.pad_y - 0.1f));

    const float scale_x = static_cast<float>(width) / static_cast<float>(plan.new_w);
    const float scale_y = static_cast<float>(height) / static_cast<float>(plan.new_h);
    plan.x0.resize(plan.new_w);
    plan.x1.resize(plan.new_w);
    plan.wx.resize(plan.new_w);
    plan.wx0.resize(plan.new_w);
    plan.x0_bytes.resize(plan.new_w);
    plan.x1_bytes.resize(plan.new_w);
    plan.y0.resize(plan.new_h);
    plan.y1.resize(plan.new_h);
    plan.wy.resize(plan.new_h);
    plan.wy0.resize(plan.new_h);
    plan.y0_bytes.resize(plan.new_h);
    plan.y1_bytes.resize(plan.new_h);
    for (int x = 0; x < plan.new_w; ++x) {
        float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        src_x = clampf(src_x, 0.0f, static_cast<float>(width - 1));
        const int x0 = static_cast<int>(std::floor(src_x));
        plan.x0[x] = x0;
        plan.x1[x] = std::min(x0 + 1, width - 1);
        plan.wx[x] = src_x - x0;
        plan.wx0[x] = 1.0f - plan.wx[x];
        plan.x0_bytes[x] = static_cast<size_t>(plan.x0[x]) * 3;
        plan.x1_bytes[x] = static_cast<size_t>(plan.x1[x]) * 3;
    }
    for (int y = 0; y < plan.new_h; ++y) {
        float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        src_y = clampf(src_y, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(src_y));
        plan.y0[y] = y0;
        plan.y1[y] = std::min(y0 + 1, height - 1);
        plan.wy[y] = src_y - y0;
        plan.wy0[y] = 1.0f - plan.wy[y];
        plan.y0_bytes[y] = static_cast<size_t>(plan.y0[y]) * width * 3;
        plan.y1_bytes[y] = static_cast<size_t>(plan.y1[y]) * width * 3;
    }

    const size_t roi_pixels = static_cast<size_t>(plan.new_w) * plan.new_h;
    plan.src00.resize(roi_pixels);
    plan.src01.resize(roi_pixels);
    plan.src10.resize(roi_pixels);
    plan.src11.resize(roi_pixels);
    plan.w00.resize(roi_pixels);
    plan.w01.resize(roi_pixels);
    plan.w10.resize(roi_pixels);
    plan.w11.resize(roi_pixels);
    for (int y = 0; y < plan.new_h; ++y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        const float wy = plan.wy[y];
        const float wy0 = 1.0f - wy;
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const size_t idx = static_cast<size_t>(y) * plan.new_w + x;
            plan.src00[idx] = (static_cast<size_t>(y0) * width + x0) * 3;
            plan.src01[idx] = (static_cast<size_t>(y0) * width + x1) * 3;
            plan.src10[idx] = (static_cast<size_t>(y1) * width + x0) * 3;
            plan.src11[idx] = (static_cast<size_t>(y1) * width + x1) * 3;
            plan.w00[idx] = wy0 * wx0;
            plan.w01[idx] = wy0 * wx;
            plan.w10[idx] = wy * wx0;
            plan.w11[idx] = wy * wx;
        }
    }
    return plan;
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

phytium::TensorMeta preprocess_bgr_letterbox(const std::vector<unsigned char>& frame, int width, int height, int input_size, ncnn::Mat& mat) {
    phytium::TensorMeta meta;
    meta.orig_w = width;
    meta.orig_h = height;
    meta.gain = std::min(static_cast<float>(input_size) / static_cast<float>(height),
                         static_cast<float>(input_size) / static_cast<float>(width));
    const int new_w = static_cast<int>(std::round(width * meta.gain));
    const int new_h = static_cast<int>(std::round(height * meta.gain));
    meta.pad_x = (input_size - new_w) / 2.0f;
    meta.pad_y = (input_size - new_h) / 2.0f;
    const int left = static_cast<int>(std::round(meta.pad_x - 0.1f));
    const int top = static_cast<int>(std::round(meta.pad_y - 0.1f));

    mat = ncnn::Mat(input_size, input_size, 3);
    const float pad = 114.0f / 255.0f;
    const int plane = input_size * input_size;
    for (int c = 0; c < 3; ++c) {
        float* ch = mat.channel(c);
        std::fill(ch, ch + plane, pad);
    }

    const float scale_x = static_cast<float>(width) / static_cast<float>(new_w);
    const float scale_y = static_cast<float>(height) / static_cast<float>(new_h);
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);

    for (int y = 0; y < new_h; ++y) {
        float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        src_y = clampf(src_y, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(src_y));
        const int y1 = std::min(y0 + 1, height - 1);
        const float wy = src_y - y0;
        for (int x = 0; x < new_w; ++x) {
            float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            src_x = clampf(src_x, 0.0f, static_cast<float>(width - 1));
            const int x0 = static_cast<int>(std::floor(src_x));
            const int x1 = std::min(x0 + 1, width - 1);
            const float wx = src_x - x0;

            const unsigned char* p00 = &frame[(static_cast<size_t>(y0) * width + x0) * 3];
            const unsigned char* p01 = &frame[(static_cast<size_t>(y0) * width + x1) * 3];
            const unsigned char* p10 = &frame[(static_cast<size_t>(y1) * width + x0) * 3];
            const unsigned char* p11 = &frame[(static_cast<size_t>(y1) * width + x1) * 3];

            float b = (1.0f - wy) * ((1.0f - wx) * p00[0] + wx * p01[0]) +
                      wy * ((1.0f - wx) * p10[0] + wx * p11[0]);
            float g = (1.0f - wy) * ((1.0f - wx) * p00[1] + wx * p01[1]) +
                      wy * ((1.0f - wx) * p10[1] + wx * p11[1]);
            float r = (1.0f - wy) * ((1.0f - wx) * p00[2] + wx * p01[2]) +
                      wy * ((1.0f - wx) * p10[2] + wx * p11[2]);

            const int dst = (top + y) * input_size + (left + x);
            dst_r[dst] = r / 255.0f;
            dst_g[dst] = g / 255.0f;
            dst_b[dst] = b / 255.0f;
        }
    }
    return meta;
}

void fill_padded_mat(ncnn::Mat& mat, int input_size) {
    mat = ncnn::Mat(input_size, input_size, 3);
    const float pad = 114.0f / 255.0f;
    const int plane = input_size * input_size;
    for (int c = 0; c < 3; ++c) {
        float* ch = mat.channel(c);
        std::fill(ch, ch + plane, pad);
    }
}

void write_precomputed_roi(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;

    for (int y = 0; y < plan.new_h; ++y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        const float wy = plan.wy[y];
        const float wy0 = 1.0f - wy;
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const unsigned char* p00 = &frame[(static_cast<size_t>(y0) * width + x0) * 3];
            const unsigned char* p01 = &frame[(static_cast<size_t>(y0) * width + x1) * 3];
            const unsigned char* p10 = &frame[(static_cast<size_t>(y1) * width + x0) * 3];
            const unsigned char* p11 = &frame[(static_cast<size_t>(y1) * width + x1) * 3];
            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx;
            const float w10 = wy * wx0;
            const float w11 = wy * wx;
            const int dst = (plan.top + y) * input_size + (plan.left + x);
            dst_b[dst] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g[dst] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_r[dst] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
        }
    }
}

void write_precomputed_roi_rowbase(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;

    for (int y = 0; y < plan.new_h; ++y) {
        const size_t row0 = static_cast<size_t>(plan.y0[y]) * width * 3;
        const size_t row1 = static_cast<size_t>(plan.y1[y]) * width * 3;
        const float wy = plan.wy[y];
        const float wy0 = 1.0f - wy;
        const int row_dst = (plan.top + y) * input_size + plan.left;
        for (int x = 0; x < plan.new_w; ++x) {
            const size_t off0 = static_cast<size_t>(plan.x0[x]) * 3;
            const size_t off1 = static_cast<size_t>(plan.x1[x]) * 3;
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const unsigned char* p00 = &frame[row0 + off0];
            const unsigned char* p01 = &frame[row0 + off1];
            const unsigned char* p10 = &frame[row1 + off0];
            const unsigned char* p11 = &frame[row1 + off1];
            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx;
            const float w10 = wy * wx0;
            const float w11 = wy * wx;
            const int dst = row_dst + x;
            dst_b[dst] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g[dst] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_r[dst] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
        }
    }
}

void write_precomputed_roi_rowbase_ptr(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;
    const unsigned char* src = frame.data();
    const int* x0_ptr = plan.x0.data();
    const int* x1_ptr = plan.x1.data();
    const float* wx_ptr = plan.wx.data();
    const size_t src_row_stride = static_cast<size_t>(width) * 3;

    for (int y = 0; y < plan.new_h; ++y) {
        const unsigned char* row0_ptr = src + static_cast<size_t>(plan.y0[y]) * src_row_stride;
        const unsigned char* row1_ptr = src + static_cast<size_t>(plan.y1[y]) * src_row_stride;
        const float wy = plan.wy[y];
        const float wy_inv = 1.0f - wy;
        const int row_dst = (plan.top + y) * input_size + plan.left;
        float* dst_b_row = dst_b + row_dst;
        float* dst_g_row = dst_g + row_dst;
        float* dst_r_row = dst_r + row_dst;
        for (int x = 0; x < plan.new_w; ++x) {
            const size_t off0 = static_cast<size_t>(x0_ptr[x]) * 3;
            const size_t off1 = static_cast<size_t>(x1_ptr[x]) * 3;
            const float wx = wx_ptr[x];
            const float wx_inv = 1.0f - wx;
            const unsigned char* p00 = row0_ptr + off0;
            const unsigned char* p01 = row0_ptr + off1;
            const unsigned char* p10 = row1_ptr + off0;
            const unsigned char* p11 = row1_ptr + off1;
            const float w00 = wy_inv * wx_inv;
            const float w01 = wy_inv * wx;
            const float w10 = wy * wx_inv;
            const float w11 = wy * wx;
            dst_b_row[x] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g_row[x] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_r_row[x] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
        }
    }
}

void write_precomputed_roi_scanline(const std::vector<unsigned char>& frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;
    const unsigned char* src = frame.data();
    const size_t* x0_bytes = plan.x0_bytes.data();
    const size_t* x1_bytes = plan.x1_bytes.data();
    const float* wx = plan.wx.data();
    const float* wx0 = plan.wx0.data();

    for (int y = 0; y < plan.new_h; ++y) {
        const unsigned char* row0 = src + plan.y0_bytes[y];
        const unsigned char* row1 = src + plan.y1_bytes[y];
        const float y_w = plan.wy[y];
        const float y_w0 = plan.wy0[y];
        const int row_dst = (plan.top + y) * input_size + plan.left;
        float* dst_b_row = dst_b + row_dst;
        float* dst_g_row = dst_g + row_dst;
        float* dst_r_row = dst_r + row_dst;
        for (int x = 0; x < plan.new_w; ++x) {
            const unsigned char* p00 = row0 + x0_bytes[x];
            const unsigned char* p01 = row0 + x1_bytes[x];
            const unsigned char* p10 = row1 + x0_bytes[x];
            const unsigned char* p11 = row1 + x1_bytes[x];
            const float x_w = wx[x];
            const float x_w0 = wx0[x];
            const float w00 = y_w0 * x_w0;
            const float w01 = y_w0 * x_w;
            const float w10 = y_w * x_w0;
            const float w11 = y_w * x_w;
            dst_b_row[x] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g_row[x] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_r_row[x] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
        }
    }
}

void write_precomputed_roi_scanline4(const std::vector<unsigned char>& frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;
    const unsigned char* src = frame.data();
    const size_t* x0_bytes = plan.x0_bytes.data();
    const size_t* x1_bytes = plan.x1_bytes.data();
    const float* wx = plan.wx.data();
    const float* wx0 = plan.wx0.data();

    for (int y = 0; y < plan.new_h; ++y) {
        const unsigned char* row0 = src + plan.y0_bytes[y];
        const unsigned char* row1 = src + plan.y1_bytes[y];
        const float y_w = plan.wy[y];
        const float y_w0 = plan.wy0[y];
        const int row_dst = (plan.top + y) * input_size + plan.left;
        float* dst_b_row = dst_b + row_dst;
        float* dst_g_row = dst_g + row_dst;
        float* dst_r_row = dst_r + row_dst;
        int x = 0;
#define PHYTIUM_SCANLINE_PIXEL(i) \
        do { \
            const int xi = x + (i); \
            const unsigned char* p00 = row0 + x0_bytes[xi]; \
            const unsigned char* p01 = row0 + x1_bytes[xi]; \
            const unsigned char* p10 = row1 + x0_bytes[xi]; \
            const unsigned char* p11 = row1 + x1_bytes[xi]; \
            const float x_w = wx[xi]; \
            const float x_w0 = wx0[xi]; \
            const float w00 = y_w0 * x_w0; \
            const float w01 = y_w0 * x_w; \
            const float w10 = y_w * x_w0; \
            const float w11 = y_w * x_w; \
            dst_b_row[xi] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255; \
            dst_g_row[xi] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255; \
            dst_r_row[xi] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255; \
        } while (0)
        for (; x + 4 <= plan.new_w; x += 4) {
            PHYTIUM_SCANLINE_PIXEL(0);
            PHYTIUM_SCANLINE_PIXEL(1);
            PHYTIUM_SCANLINE_PIXEL(2);
            PHYTIUM_SCANLINE_PIXEL(3);
        }
        for (; x < plan.new_w; ++x) {
            PHYTIUM_SCANLINE_PIXEL(0);
        }
#undef PHYTIUM_SCANLINE_PIXEL
    }
}

bool supports_fixed672_period21(const ResizePlan& plan, int input_size) {
    return input_size == 672 &&
           plan.meta.orig_w == 1280 &&
           plan.meta.orig_h == 720 &&
           plan.new_w == 672 &&
           plan.new_h == 378 &&
           plan.left == 0 &&
           plan.top == 147;
}

void write_precomputed_roi_fixed672_period21(const std::vector<unsigned char>& frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    if (!supports_fixed672_period21(plan, input_size)) {
        write_precomputed_roi_scanline4(frame, input_size, plan, mat);
        return;
    }

    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr int period = 21;
    constexpr int source_step = 40;
    constexpr float inv255 = 1.0f / 255.0f;
    const unsigned char* src = frame.data();
    const size_t src_row_stride = static_cast<size_t>(plan.meta.orig_w) * 3;
    const size_t source_x_step_bytes = static_cast<size_t>(source_step) * 3;

    for (int y_block = 0; y_block < plan.new_h / period; ++y_block) {
        const size_t y_base = static_cast<size_t>(y_block * source_step) * src_row_stride;
        for (int yi = 0; yi < period; ++yi) {
            const int y = y_block * period + yi;
            const unsigned char* row0 = src + y_base + plan.y0_bytes[yi];
            const unsigned char* row1 = src + y_base + plan.y1_bytes[yi];
            const float y_w = plan.wy[y];
            const float y_w0 = plan.wy0[y];
            const int row_dst = (plan.top + y) * input_size;
            float* dst_b_row = dst_b + row_dst;
            float* dst_g_row = dst_g + row_dst;
            float* dst_r_row = dst_r + row_dst;

            for (int x_block = 0; x_block < plan.new_w / period; ++x_block) {
                const size_t x_base = static_cast<size_t>(x_block) * source_x_step_bytes;
                const int dst_x_base = x_block * period;
                for (int xi = 0; xi < period; ++xi) {
                    const int x = dst_x_base + xi;
                    const unsigned char* p00 = row0 + x_base + plan.x0_bytes[xi];
                    const unsigned char* p01 = row0 + x_base + plan.x1_bytes[xi];
                    const unsigned char* p10 = row1 + x_base + plan.x0_bytes[xi];
                    const unsigned char* p11 = row1 + x_base + plan.x1_bytes[xi];
                    const float x_w = plan.wx[x];
                    const float x_w0 = plan.wx0[x];
                    const float w00 = y_w0 * x_w0;
                    const float w01 = y_w0 * x_w;
                    const float w10 = y_w * x_w0;
                    const float w11 = y_w * x_w;
                    dst_b_row[x] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
                    dst_g_row[x] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
                    dst_r_row[x] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
                }
            }
        }
    }
}

void write_precomputed_roi_rowpair2(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;
    const unsigned char* src = frame.data();
    const int* x0_ptr = plan.x0.data();
    const int* x1_ptr = plan.x1.data();
    const float* wx_ptr = plan.wx.data();
    const size_t src_row_stride = static_cast<size_t>(width) * 3;

    int y = 0;
    for (; y + 1 < plan.new_h; y += 2) {
        const size_t row00 = static_cast<size_t>(plan.y0[y]) * src_row_stride;
        const size_t row01 = static_cast<size_t>(plan.y1[y]) * src_row_stride;
        const size_t row10 = static_cast<size_t>(plan.y0[y + 1]) * src_row_stride;
        const size_t row11 = static_cast<size_t>(plan.y1[y + 1]) * src_row_stride;
        const float wy0 = plan.wy[y];
        const float wy0_inv = 1.0f - wy0;
        const float wy1 = plan.wy[y + 1];
        const float wy1_inv = 1.0f - wy1;
        const int dst0_base = (plan.top + y) * input_size + plan.left;
        const int dst1_base = dst0_base + input_size;

        for (int x = 0; x < plan.new_w; ++x) {
            const size_t off0 = static_cast<size_t>(x0_ptr[x]) * 3;
            const size_t off1 = static_cast<size_t>(x1_ptr[x]) * 3;
            const float wx = wx_ptr[x];
            const float wx_inv = 1.0f - wx;

            const unsigned char* p00 = src + row00 + off0;
            const unsigned char* p01 = src + row00 + off1;
            const unsigned char* p10 = src + row01 + off0;
            const unsigned char* p11 = src + row01 + off1;
            const float w00 = wy0_inv * wx_inv;
            const float w01 = wy0_inv * wx;
            const float w10 = wy0 * wx_inv;
            const float w11 = wy0 * wx;
            const int dst0 = dst0_base + x;
            dst_b[dst0] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g[dst0] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_r[dst0] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;

            const unsigned char* q00 = src + row10 + off0;
            const unsigned char* q01 = src + row10 + off1;
            const unsigned char* q10 = src + row11 + off0;
            const unsigned char* q11 = src + row11 + off1;
            const float v00 = wy1_inv * wx_inv;
            const float v01 = wy1_inv * wx;
            const float v10 = wy1 * wx_inv;
            const float v11 = wy1 * wx;
            const int dst1 = dst1_base + x;
            dst_b[dst1] = (v00 * q00[0] + v01 * q01[0] + v10 * q10[0] + v11 * q11[0]) * inv255;
            dst_g[dst1] = (v00 * q00[1] + v01 * q01[1] + v10 * q10[1] + v11 * q11[1]) * inv255;
            dst_r[dst1] = (v00 * q00[2] + v01 * q01[2] + v10 * q10[2] + v11 * q11[2]) * inv255;
        }
    }

    if (y < plan.new_h) {
        const size_t row0 = static_cast<size_t>(plan.y0[y]) * src_row_stride;
        const size_t row1 = static_cast<size_t>(plan.y1[y]) * src_row_stride;
        const float wy = plan.wy[y];
        const float wy_inv = 1.0f - wy;
        const int row_dst = (plan.top + y) * input_size + plan.left;
        for (int x = 0; x < plan.new_w; ++x) {
            const size_t off0 = static_cast<size_t>(x0_ptr[x]) * 3;
            const size_t off1 = static_cast<size_t>(x1_ptr[x]) * 3;
            const float wx = wx_ptr[x];
            const float wx_inv = 1.0f - wx;
            const unsigned char* p00 = src + row0 + off0;
            const unsigned char* p01 = src + row0 + off1;
            const unsigned char* p10 = src + row1 + off0;
            const unsigned char* p11 = src + row1 + off1;
            const float w00 = wy_inv * wx_inv;
            const float w01 = wy_inv * wx;
            const float w10 = wy * wx_inv;
            const float w11 = wy * wx;
            const int dst = row_dst + x;
            dst_b[dst] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
            dst_g[dst] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
            dst_r[dst] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
        }
    }
}

#if PHYTIUM_HAS_NEON
float32x4_t gather_channel4_f32(const unsigned char* frame, const size_t* offsets, int channel) {
    float32x4_t v = vdupq_n_f32(0.0f);
    v = vsetq_lane_f32(static_cast<float>(frame[offsets[0] + channel]), v, 0);
    v = vsetq_lane_f32(static_cast<float>(frame[offsets[1] + channel]), v, 1);
    v = vsetq_lane_f32(static_cast<float>(frame[offsets[2] + channel]), v, 2);
    v = vsetq_lane_f32(static_cast<float>(frame[offsets[3] + channel]), v, 3);
    return v;
}
#endif

void write_precomputed_roi_neon_v2(const std::vector<unsigned char>& frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv255 = 1.0f / 255.0f;
    const unsigned char* src = frame.data();

    for (int y = 0; y < plan.new_h; ++y) {
        const size_t row_base = static_cast<size_t>(y) * plan.new_w;
        const int row_dst = (plan.top + y) * input_size + plan.left;
        int x = 0;
#if PHYTIUM_HAS_NEON
        const float32x4_t inv255_v = vdupq_n_f32(inv255);
        for (; x + 4 <= plan.new_w; x += 4) {
            const size_t idx = row_base + x;
            const float32x4_t w00 = vld1q_f32(plan.w00.data() + idx);
            const float32x4_t w01 = vld1q_f32(plan.w01.data() + idx);
            const float32x4_t w10 = vld1q_f32(plan.w10.data() + idx);
            const float32x4_t w11 = vld1q_f32(plan.w11.data() + idx);

            const float32x4_t b00 = gather_channel4_f32(src, plan.src00.data() + idx, 0);
            const float32x4_t b01 = gather_channel4_f32(src, plan.src01.data() + idx, 0);
            const float32x4_t b10 = gather_channel4_f32(src, plan.src10.data() + idx, 0);
            const float32x4_t b11 = gather_channel4_f32(src, plan.src11.data() + idx, 0);
            const float32x4_t g00 = gather_channel4_f32(src, plan.src00.data() + idx, 1);
            const float32x4_t g01 = gather_channel4_f32(src, plan.src01.data() + idx, 1);
            const float32x4_t g10 = gather_channel4_f32(src, plan.src10.data() + idx, 1);
            const float32x4_t g11 = gather_channel4_f32(src, plan.src11.data() + idx, 1);
            const float32x4_t r00 = gather_channel4_f32(src, plan.src00.data() + idx, 2);
            const float32x4_t r01 = gather_channel4_f32(src, plan.src01.data() + idx, 2);
            const float32x4_t r10 = gather_channel4_f32(src, plan.src10.data() + idx, 2);
            const float32x4_t r11 = gather_channel4_f32(src, plan.src11.data() + idx, 2);

            const float32x4_t b = vmulq_f32(
                vaddq_f32(vaddq_f32(vmulq_f32(w00, b00), vmulq_f32(w01, b01)),
                          vaddq_f32(vmulq_f32(w10, b10), vmulq_f32(w11, b11))),
                inv255_v);
            const float32x4_t g = vmulq_f32(
                vaddq_f32(vaddq_f32(vmulq_f32(w00, g00), vmulq_f32(w01, g01)),
                          vaddq_f32(vmulq_f32(w10, g10), vmulq_f32(w11, g11))),
                inv255_v);
            const float32x4_t r = vmulq_f32(
                vaddq_f32(vaddq_f32(vmulq_f32(w00, r00), vmulq_f32(w01, r01)),
                          vaddq_f32(vmulq_f32(w10, r10), vmulq_f32(w11, r11))),
                inv255_v);
            vst1q_f32(dst_b + row_dst + x, b);
            vst1q_f32(dst_g + row_dst + x, g);
            vst1q_f32(dst_r + row_dst + x, r);
        }
#endif
        for (; x < plan.new_w; ++x) {
            const size_t idx = row_base + x;
            const int dst = row_dst + x;
            const size_t p00 = plan.src00[idx];
            const size_t p01 = plan.src01[idx];
            const size_t p10 = plan.src10[idx];
            const size_t p11 = plan.src11[idx];
            const float w00 = plan.w00[idx];
            const float w01 = plan.w01[idx];
            const float w10 = plan.w10[idx];
            const float w11 = plan.w11[idx];
            dst_b[dst] = (w00 * src[p00] + w01 * src[p01] + w10 * src[p10] + w11 * src[p11]) * inv255;
            dst_g[dst] = (w00 * src[p00 + 1] + w01 * src[p01 + 1] + w10 * src[p10 + 1] + w11 * src[p11 + 1]) * inv255;
            dst_r[dst] = (w00 * src[p00 + 2] + w01 * src[p01 + 2] + w10 * src[p10 + 2] + w11 * src[p11 + 2]) * inv255;
        }
    }
}

phytium::TensorMeta preprocess_bgr_letterbox_precompute_map(
    const std::vector<unsigned char>& frame,
    int width,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat
) {
    fill_padded_mat(mat, input_size);
    write_precomputed_roi(frame, width, input_size, plan, mat);
    return plan.meta;
}

phytium::TensorMeta preprocess_bgr_letterbox_precompute_map_neon_v2(
    const std::vector<unsigned char>& frame,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat
) {
    fill_padded_mat(mat, input_size);
    write_precomputed_roi_neon_v2(frame, input_size, plan, mat);
    return plan.meta;
}

void blend_store_row_neon(
    const float* row0_b,
    const float* row0_g,
    const float* row0_r,
    const float* row1_b,
    const float* row1_g,
    const float* row1_r,
    float wy0,
    float wy,
    int new_w,
    float* dst_b,
    float* dst_g,
    float* dst_r
) {
    constexpr float inv255 = 1.0f / 255.0f;
    int x = 0;
#if PHYTIUM_HAS_NEON
    const float32x4_t wy0_v = vdupq_n_f32(wy0);
    const float32x4_t wy_v = vdupq_n_f32(wy);
    const float32x4_t inv255_v = vdupq_n_f32(inv255);
    for (; x + 4 <= new_w; x += 4) {
        const float32x4_t b0 = vld1q_f32(row0_b + x);
        const float32x4_t b1 = vld1q_f32(row1_b + x);
        const float32x4_t g0 = vld1q_f32(row0_g + x);
        const float32x4_t g1 = vld1q_f32(row1_g + x);
        const float32x4_t r0 = vld1q_f32(row0_r + x);
        const float32x4_t r1 = vld1q_f32(row1_r + x);
        const float32x4_t b = vmulq_f32(vaddq_f32(vmulq_f32(wy0_v, b0), vmulq_f32(wy_v, b1)), inv255_v);
        const float32x4_t g = vmulq_f32(vaddq_f32(vmulq_f32(wy0_v, g0), vmulq_f32(wy_v, g1)), inv255_v);
        const float32x4_t r = vmulq_f32(vaddq_f32(vmulq_f32(wy0_v, r0), vmulq_f32(wy_v, r1)), inv255_v);
        vst1q_f32(dst_b + x, b);
        vst1q_f32(dst_g + x, g);
        vst1q_f32(dst_r + x, r);
    }
#endif
    for (; x < new_w; ++x) {
        dst_b[x] = (wy0 * row0_b[x] + wy * row1_b[x]) * inv255;
        dst_g[x] = (wy0 * row0_g[x] + wy * row1_g[x]) * inv255;
        dst_r[x] = (wy0 * row0_r[x] + wy * row1_r[x]) * inv255;
    }
}

phytium::TensorMeta preprocess_bgr_letterbox_row_cache_neon(
    const std::vector<unsigned char>& frame,
    int width,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat
) {
    fill_padded_mat(mat, input_size);
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    std::vector<float> row0_b(plan.new_w), row0_g(plan.new_w), row0_r(plan.new_w);
    std::vector<float> row1_b(plan.new_w), row1_g(plan.new_w), row1_r(plan.new_w);

    for (int y = 0; y < plan.new_h; ++y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const unsigned char* p00 = &frame[(static_cast<size_t>(y0) * width + x0) * 3];
            const unsigned char* p01 = &frame[(static_cast<size_t>(y0) * width + x1) * 3];
            const unsigned char* p10 = &frame[(static_cast<size_t>(y1) * width + x0) * 3];
            const unsigned char* p11 = &frame[(static_cast<size_t>(y1) * width + x1) * 3];
            row0_b[x] = wx0 * p00[0] + wx * p01[0];
            row0_g[x] = wx0 * p00[1] + wx * p01[1];
            row0_r[x] = wx0 * p00[2] + wx * p01[2];
            row1_b[x] = wx0 * p10[0] + wx * p11[0];
            row1_g[x] = wx0 * p10[1] + wx * p11[1];
            row1_r[x] = wx0 * p10[2] + wx * p11[2];
        }
        const float wy = plan.wy[y];
        const float wy0 = 1.0f - wy;
        const int row_dst = (plan.top + y) * input_size + plan.left;
        blend_store_row_neon(
            row0_b.data(), row0_g.data(), row0_r.data(),
            row1_b.data(), row1_g.data(), row1_r.data(),
            wy0, wy, plan.new_w,
            dst_b + row_dst, dst_g + row_dst, dst_r + row_dst
        );
    }
    return plan.meta;
}

phytium::TensorMeta preprocess_frame(
    const std::string& variant,
    const std::vector<unsigned char>& frame,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat
) {
    if (variant == "current_scalar") {
        return preprocess_bgr_letterbox(frame, width, height, input_size, mat);
    }
    if (variant == "precompute_map") {
        return preprocess_bgr_letterbox_precompute_map(frame, width, input_size, plan, mat);
    }
    if (variant == "precompute_map_reuse_pad_neon_v2") {
        return preprocess_bgr_letterbox_precompute_map_neon_v2(frame, input_size, plan, mat);
    }
    if (variant == "row_cache_neon") {
        return preprocess_bgr_letterbox_row_cache_neon(frame, width, input_size, plan, mat);
    }
    throw std::runtime_error("unsupported preprocess variant: " + variant);
}

bool read_exact(FILE* pipe, std::vector<unsigned char>& frame) {
    unsigned char* dst = frame.data();
    size_t remaining = frame.size();
    while (remaining > 0) {
        const size_t got = std::fread(dst, 1, remaining, pipe);
        if (got == 0) {
            return false;
        }
        dst += got;
        remaining -= got;
    }
    return true;
}

class FrameReader {
public:
    virtual ~FrameReader() = default;
    virtual bool read(std::vector<unsigned char>& frame) = 0;
    virtual int close() = 0;
    virtual std::string command() const = 0;
    virtual const char* name() const = 0;
};

class TensorFrameReader {
public:
    virtual ~TensorFrameReader() = default;
    virtual bool read(ncnn::Mat& input, const ResizePlan& plan, int input_size, double& read_ms, double& preprocess_ms) = 0;
    virtual bool read_with_bgr(
        ncnn::Mat& input,
        const ResizePlan& plan,
        int input_size,
        std::vector<unsigned char>& frame,
        int dst_width,
        int dst_height,
        double& read_ms,
        double& preprocess_ms
    ) {
        (void)frame;
        (void)dst_width;
        (void)dst_height;
        return read(input, plan, input_size, read_ms, preprocess_ms);
    }
    virtual int close() = 0;
    virtual std::string command() const = 0;
    virtual const char* name() const = 0;
};

class PipeFrameReader final : public FrameReader {
public:
    explicit PipeFrameReader(std::string command) : command_(std::move(command)) {
        pipe_ = popen(command_.c_str(), "r");
        if (!pipe_) {
            throw std::runtime_error("failed to start ffmpeg reader");
        }
    }

    ~PipeFrameReader() override {
        close();
    }

    bool read(std::vector<unsigned char>& frame) override {
        return pipe_ && read_exact(pipe_, frame);
    }

    int close() override {
        if (!pipe_) {
            return status_;
        }
        status_ = pclose(pipe_);
        pipe_ = nullptr;
        return status_;
    }

    std::string command() const override {
        return command_;
    }

    const char* name() const override {
        return "pipe";
    }

private:
    std::string command_;
    FILE* pipe_ = nullptr;
    int status_ = 0;
};

#ifdef PHYT_HAVE_FFMPEG
struct YuvToRgbCoeffs {
    float y_mul = 1.16438356f;
    float rv = 1.59602678f;
    float gu = -0.39176229f;
    float gv = -0.81296765f;
    float bu = 2.01723214f;
    bool full_range = false;
};

YuvToRgbCoeffs make_yuv_coeffs(const AVFrame* frame) {
    YuvToRgbCoeffs c;
    c.full_range = frame->color_range == AVCOL_RANGE_JPEG || static_cast<AVPixelFormat>(frame->format) == AV_PIX_FMT_YUVJ420P;
    if (frame->colorspace == AVCOL_SPC_BT709) {
        if (c.full_range) {
            c.y_mul = 1.0f;
            c.rv = 1.5748f;
            c.gu = -0.187324f;
            c.gv = -0.468124f;
            c.bu = 1.8556f;
        } else {
            c.y_mul = 1.16438356f;
            c.rv = 1.79274107f;
            c.gu = -0.21324861f;
            c.gv = -0.53290933f;
            c.bu = 2.11240179f;
        }
    } else if (c.full_range) {
        c.y_mul = 1.0f;
        c.rv = 1.402f;
        c.gu = -0.344136f;
        c.gv = -0.714136f;
        c.bu = 1.772f;
    }
    return c;
}

bool is_yuv420p_format(AVPixelFormat fmt) {
    return fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P;
}

void yuv_to_rgb(float y, float u, float v, const YuvToRgbCoeffs& c, float& r, float& g, float& b) {
    const float yy = c.full_range ? y : (y - 16.0f);
    const float uu = u - 128.0f;
    const float vv = v - 128.0f;
    const float y_scaled = c.y_mul * yy;
    r = clampf(y_scaled + c.rv * vv, 0.0f, 255.0f);
    g = clampf(y_scaled + c.gu * uu + c.gv * vv, 0.0f, 255.0f);
    b = clampf(y_scaled + c.bu * uu, 0.0f, 255.0f);
}

void write_yuv420p_direct_nearest_uv_chw(
    const AVFrame* frame,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat,
    bool parallel_rows = false,
    int parallel_threads = 0,
    bool use_neon_fast = true
) {
    const AVPixelFormat fmt = static_cast<AVPixelFormat>(frame->format);
    if (!is_yuv420p_format(fmt)) {
        throw std::runtime_error("yuv420p_direct_nearest_uv only supports yuv420p/yuvj420p decoded frames");
    }
    if (mat.empty() || mat.w != input_size || mat.h != input_size || mat.c != 3) {
        mat = ncnn::Mat(input_size, input_size, 3);
        const int plane = input_size * input_size;
        const float pad = 114.0f / 255.0f;
        for (int c = 0; c < 3; ++c) {
            float* ch = mat.channel(c);
            std::fill(ch, ch + plane, pad);
        }
    }
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);

    const uint8_t* y_plane = frame->data[0];
    const uint8_t* u_plane = frame->data[1];
    const uint8_t* v_plane = frame->data[2];
    const int y_stride = frame->linesize[0];
    const int u_stride = frame->linesize[1];
    const int v_stride = frame->linesize[2];
    const int uv_w = (frame->width + 1) / 2;
    const int uv_h = (frame->height + 1) / 2;
    const YuvToRgbCoeffs coeffs = make_yuv_coeffs(frame);

#if PHYTIUM_HAS_NEON
    if (use_neon_fast && frame->width == plan.new_w * 2 && frame->height == plan.new_h * 2 && plan.left >= 0 && plan.top >= 0) {
        auto process_neon_row = [&](int y) {
            const int y0 = y * 2;
            const int y1 = y0 + 1;
            const uint8_t* yrow0 = y_plane + static_cast<size_t>(y0) * y_stride;
            const uint8_t* yrow1 = y_plane + static_cast<size_t>(y1) * y_stride;
            const uint8_t* urow = u_plane + static_cast<size_t>(y) * u_stride;
            const uint8_t* vrow = v_plane + static_cast<size_t>(y) * v_stride;
            const int out_base = (plan.top + y) * input_size + plan.left;
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t max255 = vdupq_n_f32(255.0f);
            const float inv255 = 1.0f / 255.0f;
            const auto store4 = [&](uint16x4_t y16, uint16x4_t u16, uint16x4_t v16, int out) {
                float32x4_t yf = vcvtq_f32_u32(vmovl_u16(y16));
                yf = vmulq_n_f32(yf, 0.25f);
                float32x4_t uf = vcvtq_f32_u32(vmovl_u16(u16));
                float32x4_t vf = vcvtq_f32_u32(vmovl_u16(v16));
                uf = vsubq_f32(uf, vdupq_n_f32(128.0f));
                vf = vsubq_f32(vf, vdupq_n_f32(128.0f));
                if (!coeffs.full_range) {
                    yf = vsubq_f32(yf, vdupq_n_f32(16.0f));
                }
                const float32x4_t y_scaled = vmulq_n_f32(yf, coeffs.y_mul);
                float32x4_t r = vmlaq_n_f32(y_scaled, vf, coeffs.rv);
                float32x4_t g = vmlaq_n_f32(y_scaled, uf, coeffs.gu);
                g = vmlaq_n_f32(g, vf, coeffs.gv);
                float32x4_t b = vmlaq_n_f32(y_scaled, uf, coeffs.bu);
                r = vmaxq_f32(zero, vminq_f32(max255, r));
                g = vmaxq_f32(zero, vminq_f32(max255, g));
                b = vmaxq_f32(zero, vminq_f32(max255, b));
                vst1q_f32(dst_r + out, vmulq_n_f32(r, inv255));
                vst1q_f32(dst_g + out, vmulq_n_f32(g, inv255));
                vst1q_f32(dst_b + out, vmulq_n_f32(b, inv255));
            };

            int x = 0;
            for (; x + 7 < plan.new_w; x += 8) {
                const uint8x16_t yv0 = vld1q_u8(yrow0 + static_cast<size_t>(x) * 2);
                const uint8x16_t yv1 = vld1q_u8(yrow1 + static_cast<size_t>(x) * 2);
                const uint16x8_t ysum = vaddq_u16(vpaddlq_u8(yv0), vpaddlq_u8(yv1));
                const uint16x8_t us = vmovl_u8(vld1_u8(urow + x));
                const uint16x8_t vs = vmovl_u8(vld1_u8(vrow + x));
                store4(vget_low_u16(ysum), vget_low_u16(us), vget_low_u16(vs), out_base + x);
                store4(vget_high_u16(ysum), vget_high_u16(us), vget_high_u16(vs), out_base + x + 4);
            }
            for (; x < plan.new_w; ++x) {
                const int src_x = x * 2;
                const float yy = 0.25f * (
                    static_cast<float>(yrow0[src_x]) + static_cast<float>(yrow0[src_x + 1]) +
                    static_cast<float>(yrow1[src_x]) + static_cast<float>(yrow1[src_x + 1])
                );
                float r = 0.0f;
                float g = 0.0f;
                float b = 0.0f;
                yuv_to_rgb(yy, static_cast<float>(urow[x]), static_cast<float>(vrow[x]), coeffs, r, g, b);
                const int out = out_base + x;
                dst_r[out] = r * inv255;
                dst_g[out] = g * inv255;
                dst_b[out] = b * inv255;
            }
        };

        if (parallel_rows) {
#ifdef _OPENMP
            if (parallel_threads > 0) {
#pragma omp parallel for schedule(static) num_threads(parallel_threads)
                for (int y = 0; y < plan.new_h; ++y) {
                    process_neon_row(y);
                }
            } else {
#pragma omp parallel for schedule(static)
                for (int y = 0; y < plan.new_h; ++y) {
                    process_neon_row(y);
                }
            }
#else
            for (int y = 0; y < plan.new_h; ++y) {
                process_neon_row(y);
            }
#endif
        } else {
            for (int y = 0; y < plan.new_h; ++y) {
                process_neon_row(y);
            }
        }
        return;
    }
#endif

    auto process_row = [&](int y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        const float wy = plan.wy[y];
        const float wy0 = 1.0f - wy;
        const int uv_y = std::max(0, std::min(uv_h - 1, y0 >> 1));
        const uint8_t* yrow0 = y_plane + static_cast<size_t>(y0) * y_stride;
        const uint8_t* yrow1 = y_plane + static_cast<size_t>(y1) * y_stride;
        const uint8_t* urow = u_plane + static_cast<size_t>(uv_y) * u_stride;
        const uint8_t* vrow = v_plane + static_cast<size_t>(uv_y) * v_stride;
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const int uv_x = std::max(0, std::min(uv_w - 1, x0 >> 1));
            const float yy = wy0 * (wx0 * yrow0[x0] + wx * yrow0[x1]) +
                             wy * (wx0 * yrow1[x0] + wx * yrow1[x1]);
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            yuv_to_rgb(yy, static_cast<float>(urow[uv_x]), static_cast<float>(vrow[uv_x]), coeffs, r, g, b);
            const int out = (plan.top + y) * input_size + (plan.left + x);
            dst_r[out] = r / 255.0f;
            dst_g[out] = g / 255.0f;
            dst_b[out] = b / 255.0f;
        }
    };

    if (parallel_rows) {
#ifdef _OPENMP
        if (parallel_threads > 0) {
#pragma omp parallel for schedule(static) num_threads(parallel_threads)
            for (int y = 0; y < plan.new_h; ++y) {
                process_row(y);
            }
        } else {
#pragma omp parallel for schedule(static)
            for (int y = 0; y < plan.new_h; ++y) {
                process_row(y);
            }
        }
#else
        for (int y = 0; y < plan.new_h; ++y) {
            process_row(y);
        }
#endif
    } else {
        for (int y = 0; y < plan.new_h; ++y) {
            process_row(y);
        }
    }
}

class LinkedFfmpegFrameReader final : public FrameReader {
public:
    LinkedFfmpegFrameReader(const std::string& video, int dst_width, int dst_height)
        : dst_width_(dst_width), dst_height_(dst_height) {
        if (avformat_open_input(&fmt_, video.c_str(), nullptr, nullptr) < 0) {
            throw std::runtime_error("avformat_open_input failed");
        }
        if (avformat_find_stream_info(fmt_, nullptr) < 0) {
            throw std::runtime_error("avformat_find_stream_info failed");
        }
        for (unsigned i = 0; i < fmt_->nb_streams; ++i) {
            if (fmt_->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                stream_index_ = static_cast<int>(i);
                break;
            }
        }
        if (stream_index_ < 0) {
            throw std::runtime_error("video stream not found");
        }
        const AVCodec* decoder = avcodec_find_decoder(fmt_->streams[stream_index_]->codecpar->codec_id);
        if (!decoder) {
            throw std::runtime_error("avcodec_find_decoder failed");
        }
        codec_ = avcodec_alloc_context3(decoder);
        if (!codec_) {
            throw std::runtime_error("avcodec_alloc_context3 failed");
        }
        if (avcodec_parameters_to_context(codec_, fmt_->streams[stream_index_]->codecpar) < 0) {
            throw std::runtime_error("avcodec_parameters_to_context failed");
        }
        if (avcodec_open2(codec_, decoder, nullptr) < 0) {
            throw std::runtime_error("avcodec_open2 failed");
        }
        sws_ = sws_getContext(
            codec_->width,
            codec_->height,
            codec_->pix_fmt,
            dst_width_,
            dst_height_,
            AV_PIX_FMT_BGR24,
            SWS_BILINEAR,
            nullptr,
            nullptr,
            nullptr
        );
        if (!sws_) {
            throw std::runtime_error("sws_getContext failed");
        }
        packet_ = av_packet_alloc();
        frame_ = av_frame_alloc();
        if (!packet_ || !frame_) {
            throw std::runtime_error("failed to allocate AVPacket/AVFrame");
        }
    }

    ~LinkedFfmpegFrameReader() override {
        close();
    }

    bool read(std::vector<unsigned char>& frame) override {
        uint8_t* dst_data[4] = {nullptr, nullptr, nullptr, nullptr};
        int dst_linesize[4] = {0, 0, 0, 0};
        if (av_image_fill_arrays(dst_data, dst_linesize, frame.data(), AV_PIX_FMT_BGR24, dst_width_, dst_height_, 1) < 0) {
            throw std::runtime_error("av_image_fill_arrays failed");
        }

        while (true) {
            const int got = avcodec_receive_frame(codec_, frame_);
            if (got == 0) {
                sws_scale(sws_, frame_->data, frame_->linesize, 0, codec_->height, dst_data, dst_linesize);
                av_frame_unref(frame_);
                return true;
            }
            if (got == AVERROR_EOF) {
                return false;
            }
            if (got != AVERROR(EAGAIN)) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            if (sent_flush_) {
                return false;
            }

            bool sent_packet = false;
            while (!sent_packet) {
                const int read_ret = av_read_frame(fmt_, packet_);
                if (read_ret < 0) {
                    avcodec_send_packet(codec_, nullptr);
                    sent_flush_ = true;
                    break;
                }
                if (packet_->stream_index != stream_index_) {
                    av_packet_unref(packet_);
                    continue;
                }
                const int send_ret = avcodec_send_packet(codec_, packet_);
                av_packet_unref(packet_);
                if (send_ret == AVERROR(EAGAIN)) {
                    break;
                }
                if (send_ret < 0) {
                    throw std::runtime_error("avcodec_send_packet failed");
                }
                sent_packet = true;
            }
        }
    }

    int close() override {
        if (closed_) {
            return 0;
        }
        if (frame_) av_frame_free(&frame_);
        if (packet_) av_packet_free(&packet_);
        if (sws_) sws_freeContext(sws_);
        if (codec_) avcodec_free_context(&codec_);
        if (fmt_) avformat_close_input(&fmt_);
        closed_ = true;
        return 0;
    }

    std::string command() const override {
        return "";
    }

    const char* name() const override {
        return "ffmpeg_linked";
    }

private:
    int dst_width_ = 0;
    int dst_height_ = 0;
    AVFormatContext* fmt_ = nullptr;
    AVCodecContext* codec_ = nullptr;
    SwsContext* sws_ = nullptr;
    AVPacket* packet_ = nullptr;
    AVFrame* frame_ = nullptr;
    int stream_index_ = -1;
    bool sent_flush_ = false;
    bool closed_ = false;
};

class LinkedFfmpegYuv420pTensorReader final : public TensorFrameReader {
public:
    explicit LinkedFfmpegYuv420pTensorReader(const std::string& video, bool parallel_rows, int parallel_threads, bool use_neon_fast)
        : parallel_rows_(parallel_rows), parallel_threads_(parallel_threads), use_neon_fast_(use_neon_fast) {
        if (avformat_open_input(&fmt_, video.c_str(), nullptr, nullptr) < 0) {
            throw std::runtime_error("avformat_open_input failed");
        }
        if (avformat_find_stream_info(fmt_, nullptr) < 0) {
            throw std::runtime_error("avformat_find_stream_info failed");
        }
        for (unsigned i = 0; i < fmt_->nb_streams; ++i) {
            if (fmt_->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                stream_index_ = static_cast<int>(i);
                break;
            }
        }
        if (stream_index_ < 0) {
            throw std::runtime_error("video stream not found");
        }
        const AVCodec* decoder = avcodec_find_decoder(fmt_->streams[stream_index_]->codecpar->codec_id);
        if (!decoder) {
            throw std::runtime_error("avcodec_find_decoder failed");
        }
        codec_ = avcodec_alloc_context3(decoder);
        if (!codec_) {
            throw std::runtime_error("avcodec_alloc_context3 failed");
        }
        if (avcodec_parameters_to_context(codec_, fmt_->streams[stream_index_]->codecpar) < 0) {
            throw std::runtime_error("avcodec_parameters_to_context failed");
        }
        if (avcodec_open2(codec_, decoder, nullptr) < 0) {
            throw std::runtime_error("avcodec_open2 failed");
        }
        packet_ = av_packet_alloc();
        frame_ = av_frame_alloc();
        if (!packet_ || !frame_) {
            throw std::runtime_error("failed to allocate AVPacket/AVFrame");
        }
    }

    ~LinkedFfmpegYuv420pTensorReader() override {
        close();
    }

    bool read(ncnn::Mat& input, const ResizePlan& plan, int input_size, double& read_ms, double& preprocess_ms) override {
        return read_impl(input, plan, input_size, nullptr, 0, 0, read_ms, preprocess_ms);
    }

    bool read_with_bgr(
        ncnn::Mat& input,
        const ResizePlan& plan,
        int input_size,
        std::vector<unsigned char>& frame,
        int dst_width,
        int dst_height,
        double& read_ms,
        double& preprocess_ms
    ) override {
        return read_impl(input, plan, input_size, &frame, dst_width, dst_height, read_ms, preprocess_ms);
    }

    bool read_impl(
        ncnn::Mat& input,
        const ResizePlan& plan,
        int input_size,
        std::vector<unsigned char>* bgr_frame,
        int dst_width,
        int dst_height,
        double& read_ms,
        double& preprocess_ms
    ) {
        const auto read_start = std::chrono::high_resolution_clock::now();
        while (true) {
            const int got = avcodec_receive_frame(codec_, frame_);
            if (got == 0) {
                const auto decode_done = std::chrono::high_resolution_clock::now();
                write_yuv420p_direct_nearest_uv_chw(
                    frame_, input_size, plan, input, parallel_rows_, parallel_threads_, use_neon_fast_
                );
                const auto preprocess_done = std::chrono::high_resolution_clock::now();
                double bgr_ms = 0.0;
                if (bgr_frame) {
                    const auto bgr0 = std::chrono::high_resolution_clock::now();
                    write_bgr_frame(frame_, *bgr_frame, dst_width, dst_height);
                    const auto bgr1 = std::chrono::high_resolution_clock::now();
                    bgr_ms = std::chrono::duration<double, std::milli>(bgr1 - bgr0).count();
                }
                read_ms = std::chrono::duration<double, std::milli>(decode_done - read_start).count() + bgr_ms;
                preprocess_ms = std::chrono::duration<double, std::milli>(preprocess_done - decode_done).count();
                av_frame_unref(frame_);
                return true;
            }
            if (got == AVERROR_EOF) {
                return false;
            }
            if (got != AVERROR(EAGAIN)) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            if (sent_flush_) {
                return false;
            }

            bool sent_packet = false;
            while (!sent_packet) {
                const int read_ret = av_read_frame(fmt_, packet_);
                if (read_ret < 0) {
                    avcodec_send_packet(codec_, nullptr);
                    sent_flush_ = true;
                    break;
                }
                if (packet_->stream_index != stream_index_) {
                    av_packet_unref(packet_);
                    continue;
                }
                const int send_ret = avcodec_send_packet(codec_, packet_);
                av_packet_unref(packet_);
                if (send_ret == AVERROR(EAGAIN)) {
                    break;
                }
                if (send_ret < 0) {
                    throw std::runtime_error("avcodec_send_packet failed");
                }
                sent_packet = true;
            }
        }
    }

    int close() override {
        if (closed_) {
            return 0;
        }
        if (frame_) av_frame_free(&frame_);
        if (packet_) av_packet_free(&packet_);
        if (bgr_sws_) sws_freeContext(bgr_sws_);
        if (codec_) avcodec_free_context(&codec_);
        if (fmt_) avformat_close_input(&fmt_);
        closed_ = true;
        return 0;
    }

    std::string command() const override {
        return "";
    }

    const char* name() const override {
        return "ffmpeg_linked_yuv420p";
    }

private:
    void ensure_bgr_sws(const AVFrame* frame, int dst_width, int dst_height) {
        const AVPixelFormat src_format = static_cast<AVPixelFormat>(frame->format);
        if (bgr_sws_ && bgr_src_width_ == frame->width && bgr_src_height_ == frame->height &&
            bgr_src_format_ == src_format && bgr_dst_width_ == dst_width && bgr_dst_height_ == dst_height) {
            return;
        }
        if (bgr_sws_) {
            sws_freeContext(bgr_sws_);
            bgr_sws_ = nullptr;
        }
        bgr_sws_ = sws_getContext(
            frame->width,
            frame->height,
            src_format,
            dst_width,
            dst_height,
            AV_PIX_FMT_BGR24,
            SWS_BILINEAR,
            nullptr,
            nullptr,
            nullptr
        );
        if (!bgr_sws_) {
            throw std::runtime_error("sws_getContext for YUV direct BGR output failed");
        }
        bgr_src_width_ = frame->width;
        bgr_src_height_ = frame->height;
        bgr_src_format_ = src_format;
        bgr_dst_width_ = dst_width;
        bgr_dst_height_ = dst_height;
    }

    void write_bgr_frame(const AVFrame* frame, std::vector<unsigned char>& bgr_frame, int dst_width, int dst_height) {
        if (dst_width <= 0 || dst_height <= 0) {
            throw std::runtime_error("invalid YUV direct BGR output size");
        }
        const size_t required = static_cast<size_t>(dst_width) * static_cast<size_t>(dst_height) * 3;
        if (bgr_frame.size() != required) {
            bgr_frame.resize(required);
        }
        ensure_bgr_sws(frame, dst_width, dst_height);
        uint8_t* dst_data[4] = {nullptr, nullptr, nullptr, nullptr};
        int dst_linesize[4] = {0, 0, 0, 0};
        if (av_image_fill_arrays(dst_data, dst_linesize, bgr_frame.data(), AV_PIX_FMT_BGR24, dst_width, dst_height, 1) < 0) {
            throw std::runtime_error("av_image_fill_arrays for YUV direct BGR output failed");
        }
        sws_scale(bgr_sws_, frame->data, frame->linesize, 0, frame->height, dst_data, dst_linesize);
    }

    AVFormatContext* fmt_ = nullptr;
    AVCodecContext* codec_ = nullptr;
    SwsContext* bgr_sws_ = nullptr;
    AVPacket* packet_ = nullptr;
    AVFrame* frame_ = nullptr;
    int bgr_src_width_ = 0;
    int bgr_src_height_ = 0;
    AVPixelFormat bgr_src_format_ = AV_PIX_FMT_NONE;
    int bgr_dst_width_ = 0;
    int bgr_dst_height_ = 0;
    int stream_index_ = -1;
    bool sent_flush_ = false;
    bool closed_ = false;
    bool parallel_rows_ = false;
    int parallel_threads_ = 0;
    bool use_neon_fast_ = true;
};
#endif

void draw_rect(std::vector<unsigned char>& frame, int width, int height, const phytium::Detection& det) {
    const int x1 = std::max(0, std::min(width - 1, static_cast<int>(std::round(det.x1))));
    const int y1 = std::max(0, std::min(height - 1, static_cast<int>(std::round(det.y1))));
    const int x2 = std::max(0, std::min(width - 1, static_cast<int>(std::round(det.x2))));
    const int y2 = std::max(0, std::min(height - 1, static_cast<int>(std::round(det.y2))));
    if (x2 <= x1 || y2 <= y1) {
        return;
    }
    const int thickness = 2;
    const unsigned char b = 40;
    const unsigned char g = 220;
    const unsigned char r = 80;
    auto put = [&](int x, int y) {
        if (x < 0 || x >= width || y < 0 || y >= height) {
            return;
        }
        unsigned char* p = &frame[(static_cast<size_t>(y) * width + x) * 3];
        p[0] = b;
        p[1] = g;
        p[2] = r;
    };
    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            put(x, y1 + t);
            put(x, y2 - t);
        }
        for (int y = y1; y <= y2; ++y) {
            put(x1 + t, y);
            put(x2 - t, y);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = arg_value(argc, argv, "--param", "");
    const std::string bin_path = arg_value(argc, argv, "--bin", "");
    const std::string video_path = arg_value(argc, argv, "--video", "");
    const std::string output_video = arg_value(argc, argv, "--output-video", "");
    const std::string output_name_arg = arg_value(argc, argv, "--output-blob", "");
    const std::string output_profile_arg = arg_value(argc, argv, "--output-profile", "out0_baseline");
    const std::string perlevel_box_outputs_arg = arg_value(argc, argv, "--perlevel-box-outputs", "300,326,352");
    const std::string perlevel_cls_outputs_arg = arg_value(argc, argv, "--perlevel-cls-outputs", "301,327,353");
    const std::string perlevel_strides_arg = arg_value(argc, argv, "--perlevel-strides", "8,16,32");
    const std::string perlevel_rp_ranges_arg = arg_value(argc, argv, "--perlevel-rp-ranges", "");
    const std::string dfl_layout_arg = arg_value(argc, argv, "--dfl-layout", "coord_bin");
    const std::string dfl_centers_arg = arg_value(argc, argv, "--dfl-centers", "");
    const std::string preprocess_variant = arg_value(argc, argv, "--preprocess-variant", "current_scalar");
    const std::string video_reader_arg = arg_value(argc, argv, "--video-reader", "pipe");
    const int width = int_arg(argc, argv, "--width", 0);
    const int height = int_arg(argc, argv, "--height", 0);
    const double fps = double_arg(argc, argv, "--fps", 25.0);
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int preprocess_threads = int_arg(argc, argv, "--preprocess-threads", 0);
    const int warmup = int_arg(argc, argv, "--warmup", 2);
    const int packing = int_arg(argc, argv, "--packing", 1);
    const int max_frames = int_arg(argc, argv, "--max-frames", 100);
    const int max_keep = int_arg(argc, argv, "--max-keep", 300);
    const int draw = int_arg(argc, argv, "--draw", 1);
    const int dfl_regmax = int_arg(argc, argv, "--dfl-regmax", 0);
    const float dfl_rp_range = float_arg(argc, argv, "--dfl-rp-range", 0.0f);
    const float conf_thr = float_arg(argc, argv, "--conf", 0.25f);
    const float iou_thr = float_arg(argc, argv, "--iou", 0.45f);
    const bool yuv420p_direct = preprocess_variant == "yuv420p_direct_nearest_uv" ||
                                preprocess_variant == "yuv420p_direct_nearest_uv_omp" ||
                                preprocess_variant == "yuv420p_direct_nearest_uv_scalar" ||
                                preprocess_variant == "yuv420p_direct_nearest_uv_scalar_omp";
    const bool yuv420p_parallel_rows = preprocess_variant == "yuv420p_direct_nearest_uv_omp" ||
                                      preprocess_variant == "yuv420p_direct_nearest_uv_scalar_omp";
    const bool yuv420p_use_neon_fast = preprocess_variant == "yuv420p_direct_nearest_uv" ||
                                       preprocess_variant == "yuv420p_direct_nearest_uv_omp";

    if (param_path.empty() || bin_path.empty() || video_path.empty() || width <= 0 || height <= 0 || input_size <= 0) {
        std::cerr << "Usage: ncnn_video_e2e --param model.param --bin model.bin --video input.mp4 "
                  << "--width W --height H [--fps 25 --output-video out.mp4 "
                  << "--output-profile out0_baseline|tail301_fast --output-blob out0 "
                  << "|perlevel_tail_fast --perlevel-box-outputs 300,326,352 "
                  << "--perlevel-cls-outputs 301,327,353 --perlevel-strides 8,16,32 "
                  << "--perlevel-rp-ranges 0,15,15 "
                  << "--video-reader pipe|ffmpeg_linked|ffmpeg_linked_yuv420p "
                  << "--preprocess-variant current_scalar|precompute_map|precompute_map_reuse_pad|precompute_map_reuse_pad_rowbase|precompute_map_reuse_pad_rowbase_ptr|precompute_map_reuse_pad_scanline|precompute_map_reuse_pad_scanline4|precompute_map_reuse_pad_fixed672p21|precompute_map_reuse_pad_rowpair2|precompute_map_reuse_pad_neon_v2|row_cache_neon|yuv420p_direct_nearest_uv|yuv420p_direct_nearest_uv_omp|yuv420p_direct_nearest_uv_scalar|yuv420p_direct_nearest_uv_scalar_omp "
                  << "--input-size 640 --threads 8 --preprocess-threads 0 --packing 1 --warmup 2 --max-frames 100 "
                  << "--conf 0.25 --iou 0.45 --max-keep 300 --draw 1 --dfl-layout coord_bin "
                  << "--dfl-regmax 0 --dfl-rp-range 0 --dfl-centers \"\"]\n";
        return 2;
    }
    phytium::OutputProfile output_profile;
    phytium::DflLayout dfl_layout;
    phytium::DflDecodeConfig dfl_config;
    std::vector<std::string> perlevel_box_outputs;
    std::vector<std::string> perlevel_cls_outputs;
    std::vector<int> perlevel_strides;
    std::vector<phytium::DflDecodeConfig> perlevel_dfl_configs;
    try {
        output_profile = phytium::parse_output_profile(output_profile_arg);
        dfl_layout = phytium::parse_dfl_layout(dfl_layout_arg);
        dfl_config = phytium::make_dfl_decode_config(dfl_layout, dfl_regmax, dfl_rp_range, dfl_centers_arg);
        perlevel_box_outputs = split_csv_string(perlevel_box_outputs_arg);
        perlevel_cls_outputs = split_csv_string(perlevel_cls_outputs_arg);
        perlevel_strides = split_csv_int(perlevel_strides_arg);
        const std::vector<float> perlevel_rp_ranges = split_csv_float(perlevel_rp_ranges_arg);
        if (output_profile == phytium::OutputProfile::PerLevelTailFast &&
            (perlevel_box_outputs.size() != perlevel_cls_outputs.size() ||
             perlevel_box_outputs.size() != perlevel_strides.size() ||
             perlevel_box_outputs.empty())) {
            throw std::runtime_error("perlevel_tail_fast requires matched box, cls, and stride lists");
        }
        perlevel_dfl_configs = make_perlevel_dfl_configs(dfl_config, perlevel_rp_ranges, perlevel_box_outputs.size());
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 2;
    }
    const ResizePlan resize_plan = build_resize_plan(width, height, input_size);
#if PHYTIUM_HAS_NEON
    const bool yuv420p_neon_fast_path =
        yuv420p_direct && yuv420p_use_neon_fast && width == resize_plan.new_w * 2 && height == resize_plan.new_h * 2;
#else
    const bool yuv420p_neon_fast_path = false;
#endif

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
    const char* output_name = output_name_arg.empty()
        ? phytium::output_blob_for_profile(output_profile, "")
        : phytium::output_blob_for_profile(output_profile, output_name_arg.c_str());

    std::string read_cmd = "ffmpeg -nostdin -hide_banner -loglevel error -i " + shell_quote(video_path) + " ";
    if (max_frames > 0) {
        read_cmd += "-frames:v " + std::to_string(max_frames) + " ";
    }
    read_cmd += "-f rawvideo -pix_fmt bgr24 -";
    std::unique_ptr<FrameReader> reader;
    std::unique_ptr<TensorFrameReader> tensor_reader;
    try {
        if (yuv420p_direct) {
            if (video_reader_arg != "ffmpeg_linked_yuv420p" && video_reader_arg != "ffmpeg_linked") {
                std::cerr << "yuv420p_direct_nearest_uv requires --video-reader ffmpeg_linked_yuv420p\n";
                return 2;
            }
#ifdef PHYT_HAVE_FFMPEG
            tensor_reader = std::make_unique<LinkedFfmpegYuv420pTensorReader>(
                video_path, yuv420p_parallel_rows, preprocess_threads, yuv420p_use_neon_fast
            );
#else
            std::cerr << "yuv420p_direct_nearest_uv requested but FFmpeg dev libraries were not enabled at build time\n";
            return 6;
#endif
        } else if (video_reader_arg == "pipe") {
            reader = std::make_unique<PipeFrameReader>(read_cmd);
        } else if (video_reader_arg == "ffmpeg_linked") {
#ifdef PHYT_HAVE_FFMPEG
            reader = std::make_unique<LinkedFfmpegFrameReader>(video_path, width, height);
#else
            std::cerr << "ffmpeg_linked reader requested but FFmpeg dev libraries were not enabled at build time\n";
            return 6;
#endif
        } else {
            std::cerr << "unsupported video reader: " << video_reader_arg << "\n";
            return 2;
        }
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 6;
    }

    FILE* writer = nullptr;
    std::string write_cmd;
    if (!output_video.empty()) {
        const double out_fps = fps > 0.0 ? fps : 25.0;
        write_cmd = "ffmpeg -y -nostdin -hide_banner -loglevel error -f rawvideo -pix_fmt bgr24 -s " +
                    std::to_string(width) + "x" + std::to_string(height) + " -r " + std::to_string(out_fps) +
                    " -i - -an -c:v mpeg4 -q:v 4 -pix_fmt yuv420p " + shell_quote(output_video);
        writer = popen(write_cmd.c_str(), "w");
        if (!writer) {
            std::cerr << "failed to start ffmpeg writer\n";
            return 7;
        }
    }

    std::vector<unsigned char> frame(static_cast<size_t>(width) * height * 3);
    ncnn::Mat reusable_input;
    if (preprocess_variant == "precompute_map_reuse_pad" ||
        preprocess_variant == "precompute_map_reuse_pad_rowbase" ||
        preprocess_variant == "precompute_map_reuse_pad_rowbase_ptr" ||
        preprocess_variant == "precompute_map_reuse_pad_scanline" ||
        preprocess_variant == "precompute_map_reuse_pad_scanline4" ||
        preprocess_variant == "precompute_map_reuse_pad_fixed672p21" ||
        preprocess_variant == "precompute_map_reuse_pad_rowpair2" ||
        preprocess_variant == "precompute_map_reuse_pad_neon_v2" ||
        yuv420p_direct) {
        fill_padded_mat(reusable_input, input_size);
    }
    std::vector<double> read_ms;
    std::vector<double> preprocess_ms;
    std::vector<double> inference_ms;
    std::vector<double> decode_ms;
    std::vector<double> nms_ms;
    std::vector<double> postprocess_ms;
    std::vector<double> draw_ms;
    std::vector<double> encode_ms;
    std::vector<double> total_ms;
    std::vector<double> candidate_counts;
    std::vector<double> keep_counts;
    ncnn::Mat output;

    int frames = 0;
    int reader_status = 0;
    int writer_status = 0;
    try {
        while (max_frames <= 0 || frames < max_frames) {
            auto t_read0 = std::chrono::high_resolution_clock::now();
            auto t_read1 = t_read0;
            double rd = 0.0;
            double pre = 0.0;
            ncnn::Mat yuv_ready_input;
            if (yuv420p_direct) {
                const bool need_bgr_frame = writer != nullptr;
                const bool ok = need_bgr_frame
                    ? tensor_reader->read_with_bgr(reusable_input, resize_plan, input_size, frame, width, height, rd, pre)
                    : tensor_reader->read(reusable_input, resize_plan, input_size, rd, pre);
                if (!ok) {
                    break;
                }
                yuv_ready_input = reusable_input;
            } else {
                if (!reader->read(frame)) {
                    break;
                }
                t_read1 = std::chrono::high_resolution_clock::now();
            }

            if (frames == 0 && warmup > 0) {
                ncnn::Mat warm_input;
                if (yuv420p_direct) {
                    warm_input = yuv_ready_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad") {
                    write_precomputed_roi(frame, width, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_rowbase") {
                    write_precomputed_roi_rowbase(frame, width, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_rowbase_ptr") {
                    write_precomputed_roi_rowbase_ptr(frame, width, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_scanline") {
                    write_precomputed_roi_scanline(frame, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_scanline4") {
                    write_precomputed_roi_scanline4(frame, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_fixed672p21") {
                    write_precomputed_roi_fixed672_period21(frame, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_rowpair2") {
                    write_precomputed_roi_rowpair2(frame, width, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else if (preprocess_variant == "precompute_map_reuse_pad_neon_v2") {
                    write_precomputed_roi_neon_v2(frame, input_size, resize_plan, reusable_input);
                    warm_input = reusable_input;
                } else {
                    preprocess_frame(preprocess_variant, frame, width, height, input_size, resize_plan, warm_input);
                }
                for (int i = 0; i < warmup; ++i) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input(input_names[0], warm_input);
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
            }

            auto t_pre0 = std::chrono::high_resolution_clock::now();
            ncnn::Mat input;
            phytium::TensorMeta meta;
            if (yuv420p_direct) {
                input = yuv_ready_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad") {
                write_precomputed_roi(frame, width, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_rowbase") {
                write_precomputed_roi_rowbase(frame, width, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_rowbase_ptr") {
                write_precomputed_roi_rowbase_ptr(frame, width, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_scanline") {
                write_precomputed_roi_scanline(frame, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_scanline4") {
                write_precomputed_roi_scanline4(frame, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_fixed672p21") {
                write_precomputed_roi_fixed672_period21(frame, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_rowpair2") {
                write_precomputed_roi_rowpair2(frame, width, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else if (preprocess_variant == "precompute_map_reuse_pad_neon_v2") {
                write_precomputed_roi_neon_v2(frame, input_size, resize_plan, reusable_input);
                input = reusable_input;
                meta = resize_plan.meta;
            } else {
                meta = preprocess_frame(preprocess_variant, frame, width, height, input_size, resize_plan, input);
            }
            auto t_pre1 = std::chrono::high_resolution_clock::now();

            ncnn::Extractor ex = net.create_extractor();
            auto t_infer0 = std::chrono::high_resolution_clock::now();
            ex.input(input_names[0], input);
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
            auto t_infer1 = std::chrono::high_resolution_clock::now();
            if (ret != 0) {
                std::cerr << "extract failed: " << ret << "\n";
                if (writer) {
                    pclose(writer);
                }
                return 8;
            }

            auto t_dec0 = std::chrono::high_resolution_clock::now();
            std::vector<phytium::Detection> detections;
            if (output_profile == phytium::OutputProfile::Tail301Fast) {
                detections = phytium::decode_tail301(output, meta, input_size, dfl_config, conf_thr);
            } else if (output_profile == phytium::OutputProfile::PerLevelTailFast) {
                detections = phytium::decode_perlevel_tail(perlevel_boxes, perlevel_cls, meta, perlevel_strides, perlevel_dfl_configs, conf_thr);
            } else {
                detections = phytium::decode_out0(output, meta, conf_thr);
            }
            auto t_dec1 = std::chrono::high_resolution_clock::now();
            std::vector<int> keep = phytium::nms_indices(detections, iou_thr, max_keep);
            auto t_nms1 = std::chrono::high_resolution_clock::now();

            auto t_draw0 = std::chrono::high_resolution_clock::now();
            if (draw != 0 && writer) {
                for (int idx : keep) {
                    draw_rect(frame, width, height, detections[static_cast<size_t>(idx)]);
                }
            }
            auto t_draw1 = std::chrono::high_resolution_clock::now();

            auto t_enc0 = std::chrono::high_resolution_clock::now();
            if (writer) {
                const size_t written = std::fwrite(frame.data(), 1, frame.size(), writer);
                if (written != frame.size()) {
                    std::cerr << "failed to write raw frame to ffmpeg writer\n";
                    break;
                }
            }
            auto t_enc1 = std::chrono::high_resolution_clock::now();

            if (!yuv420p_direct) {
                rd = std::chrono::duration<double, std::milli>(t_read1 - t_read0).count();
                pre = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
            }
            const double inf = std::chrono::duration<double, std::milli>(t_infer1 - t_infer0).count();
            const double dec = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
            const double nms = std::chrono::duration<double, std::milli>(t_nms1 - t_dec1).count();
            const double drw = std::chrono::duration<double, std::milli>(t_draw1 - t_draw0).count();
            const double enc = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
            read_ms.push_back(rd);
            preprocess_ms.push_back(pre);
            inference_ms.push_back(inf);
            decode_ms.push_back(dec);
            nms_ms.push_back(nms);
            postprocess_ms.push_back(dec + nms);
            draw_ms.push_back(drw);
            encode_ms.push_back(enc);
            total_ms.push_back(rd + pre + inf + dec + nms + drw + enc);
            candidate_counts.push_back(static_cast<double>(detections.size()));
            keep_counts.push_back(static_cast<double>(keep.size()));
            ++frames;
        }
    } catch (const std::exception& exc) {
        if (writer) {
            pclose(writer);
        }
        std::cerr << exc.what() << "\n";
        return 9;
    }

    if (writer) {
        writer_status = pclose(writer);
    }
    reader_status = tensor_reader ? tensor_reader->close() : (reader ? reader->close() : -1);

    const Stats read_s = summarize(read_ms);
    const Stats pre_s = summarize(preprocess_ms);
    const Stats infer_s = summarize(inference_ms);
    const Stats decode_s = summarize(decode_ms);
    const Stats nms_s = summarize(nms_ms);
    const Stats post_s = summarize(postprocess_ms);
    const Stats draw_s = summarize(draw_ms);
    const Stats encode_s = summarize(encode_ms);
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
              << "  \"video\": \"" << json_escape(video_path) << "\",\n"
              << "  \"output_video\": \"" << json_escape(output_video) << "\",\n"
              << "  \"video_reader\": \"" << json_escape(tensor_reader ? tensor_reader->name() : (reader ? reader->name() : video_reader_arg.c_str())) << "\",\n"
              << "  \"read_command\": \"" << json_escape(tensor_reader ? tensor_reader->command() : (reader ? reader->command() : read_cmd)) << "\",\n"
              << "  \"write_command\": \"" << json_escape(write_cmd) << "\",\n"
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
              << "  \"preprocess_variant\": \"" << json_escape(preprocess_variant) << "\",\n"
              << "  \"yuv420p_neon_fast_path\": " << (yuv420p_neon_fast_path ? "true" : "false") << ",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"width\": " << width << ",\n"
              << "  \"height\": " << height << ",\n"
              << "  \"source_fps\": " << fps << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"preprocess_threads\": " << preprocess_threads << ",\n"
              << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
              << "  \"warmup\": " << warmup << ",\n"
              << "  \"max_frames\": " << max_frames << ",\n"
              << "  \"frames\": " << frames << ",\n"
              << "  \"conf\": " << conf_thr << ",\n"
              << "  \"iou\": " << iou_thr << ",\n"
              << "  \"max_keep\": " << max_keep << ",\n"
              << "  \"draw\": " << (draw != 0 ? "true" : "false") << ",\n"
              << "  \"reader_status\": " << reader_status << ",\n"
              << "  \"writer_status\": " << writer_status << ",\n"
              << "  \"output_shape\": [" << output.w << ", " << output.h << ", " << output.c << ", " << output.dims << "],\n"
              << "  \"timing\": {\n";
    print_stats_json("read", read_s, true);
    print_stats_json("preprocess", pre_s, true);
    print_stats_json("inference", infer_s, true);
    print_stats_json("decode", decode_s, true);
    print_stats_json("nms", nms_s, true);
    print_stats_json("postprocess", post_s, true);
    print_stats_json("draw", draw_s, true);
    print_stats_json("encode", encode_s, true);
    print_stats_json("total", total_s, false);
    std::cout << "  },\n"
              << "  \"mean_candidates\": " << candidate_s.mean << ",\n"
              << "  \"p95_candidates\": " << candidate_s.p95 << ",\n"
              << "  \"mean_kept\": " << keep_s.mean << ",\n"
              << "  \"p95_kept\": " << keep_s.p95 << ",\n"
              << "  \"fps_mean\": " << (total_s.mean > 0.0 ? 1000.0 / total_s.mean : 0.0) << "\n"
              << "}\n";
    return frames > 0 ? 0 : 10;
}

