#include "net.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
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

struct CompareStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double cosine = 0.0;
    double mean_keep_iou = 0.0;
    double mean_candidate_delta = 0.0;
    double mean_keep_delta = 0.0;
    int samples = 0;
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
    uint32_t magic = 0, count = 0, w = 0, h = 0, c = 0;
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
    while (p < obj.size() && std::strchr(" \t\r\n", obj[p])) {
        ++p;
    }
    char* end = nullptr;
    out = std::strtod(obj.c_str() + p, &end);
    return end != obj.c_str() + p;
}

std::vector<TensorMeta> default_meta(size_t count, int input_size) {
    std::vector<TensorMeta> metas(count);
    for (TensorMeta& m : metas) {
        m.orig_h = input_size;
        m.orig_w = input_size;
        m.gain = 1.0f;
        m.pad_x = 0.0f;
        m.pad_y = 0.0f;
    }
    return metas;
}

std::vector<TensorMeta> read_meta_json(const std::string& path, size_t count, int input_size) {
    if (path.empty()) {
        return default_meta(count, input_size);
    }
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("failed to open meta json: " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<TensorMeta> metas;
    size_t rows = text.find("\"rows\"");
    if (rows == std::string::npos) {
        return default_meta(count, input_size);
    }
    size_t p = text.find('{', rows);
    while (p != std::string::npos && metas.size() < count) {
        size_t q = text.find('}', p + 1);
        if (q == std::string::npos) {
            break;
        }
        const std::string obj = text.substr(p, q - p + 1);
        double v = 0.0;
        TensorMeta meta;
        if (extract_number(obj, "orig_h", v)) meta.orig_h = static_cast<int>(v);
        if (extract_number(obj, "orig_w", v)) meta.orig_w = static_cast<int>(v);
        if (extract_number(obj, "gain", v)) meta.gain = static_cast<float>(v);
        if (extract_number(obj, "pad_x", v)) meta.pad_x = static_cast<float>(v);
        if (extract_number(obj, "pad_y", v)) meta.pad_y = static_cast<float>(v);
        metas.push_back(meta);
        p = text.find('{', q + 1);
    }
    while (metas.size() < count) {
        metas.push_back(default_meta(1, input_size)[0]);
    }
    return metas;
}

Stats summarize(const std::vector<double>& values) {
    if (values.empty()) return {};
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    auto pct = [&](double p) {
        const double pos = (sorted.size() - 1) * p;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, sorted.size() - 1);
        const double frac = pos - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };
    return {sum / sorted.size(), pct(0.50), pct(0.95), sorted.front(), sorted.back()};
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

struct Anchor {
    float x = 0.0f;
    float y = 0.0f;
    float stride = 8.0f;
};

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

float dfl_value(const ncnn::Mat& tail, int anchor, int coord, int layout) {
    float logits[16];
    float maxv = -std::numeric_limits<float>::infinity();
    for (int b = 0; b < 16; ++b) {
        const int feature = layout == 0 ? coord * 16 + b : b * 4 + coord;
        logits[b] = mat_feature(tail, anchor, feature);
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

void decode_box_from_tail(const ncnn::Mat& tail, int anchor, int input_size, int layout, float box[4]) {
    const float l = dfl_value(tail, anchor, 0, layout);
    const float t = dfl_value(tail, anchor, 1, layout);
    const float r = dfl_value(tail, anchor, 2, layout);
    const float b = dfl_value(tail, anchor, 3, layout);
    const Anchor a = anchor_at(anchor, input_size);
    box[0] = (a.x + (r - l) * 0.5f) * a.stride;
    box[1] = (a.y + (b - t) * 0.5f) * a.stride;
    box[2] = (l + r) * a.stride;
    box[3] = (t + b) * a.stride;
}

std::vector<float> reconstruct_out0_from_301(const ncnn::Mat& tail, int input_size, int layout) {
    if (tail.dims != 2 || tail.h < 144) {
        throw std::runtime_error("tail blob 301 must have shape anchors x 144");
    }
    const int anchors = tail.w;
    std::vector<float> out(static_cast<size_t>(anchors) * 84);
    for (int a = 0; a < anchors; ++a) {
        float box[4];
        decode_box_from_tail(tail, a, input_size, layout, box);
        for (int f = 0; f < 4; ++f) {
            out[static_cast<size_t>(f) * anchors + a] = box[f];
        }
        for (int c = 0; c < 80; ++c) {
            out[static_cast<size_t>(4 + c) * anchors + a] = sigmoid(mat_feature(tail, a, 64 + c));
        }
    }
    return out;
}

std::vector<Detection> decode_yolo_out0(const ncnn::Mat& out, const TensorMeta& meta, float conf_thr) {
    const int anchors = out.w;
    const int features = out.h;
    if (out.dims != 2 || features < 84) {
        throw std::runtime_error("unsupported out0 shape");
    }
    std::vector<Detection> detections;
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
        const float cx = mat_feature(out, a, 0);
        const float cy = mat_feature(out, a, 1);
        const float bw = mat_feature(out, a, 2);
        const float bh = mat_feature(out, a, 3);
        Detection det;
        det.x1 = clampf((cx - bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
        det.y1 = clampf((cy - bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
        det.x2 = clampf((cx + bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
        det.y2 = clampf((cy + bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
        det.score = best;
        det.class_id = class_id;
        detections.push_back(det);
    }
    return detections;
}

std::vector<Detection> fast_decode_301(const ncnn::Mat& tail, const TensorMeta& meta, int input_size, int layout, float conf_thr) {
    const int anchors = tail.w;
    const float logit_thr = std::log(conf_thr / std::max(1.0f - conf_thr, 1e-6f));
    std::vector<Detection> detections;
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
        const float best = sigmoid(best_logit);
        float box[4];
        decode_box_from_tail(tail, a, input_size, layout, box);
        const float cx = box[0], cy = box[1], bw = box[2], bh = box[3];
        Detection det;
        det.x1 = clampf((cx - bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
        det.y1 = clampf((cy - bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
        det.x2 = clampf((cx + bw * 0.5f - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w - 1));
        det.y2 = clampf((cy + bh * 0.5f - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h - 1));
        det.score = best;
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

std::vector<int> nms(const std::vector<Detection>& detections, float iou_thr, int max_keep) {
    std::vector<int> order(detections.size());
    for (size_t i = 0; i < detections.size(); ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return detections[a].score > detections[b].score; });
    std::vector<unsigned char> suppressed(detections.size(), 0);
    std::vector<int> keep;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int i = order[oi];
        if (suppressed[i]) continue;
        keep.push_back(i);
        if (max_keep > 0 && static_cast<int>(keep.size()) >= max_keep) break;
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const int j = order[oj];
            if (!suppressed[j] && box_iou(detections[i], detections[j]) > iou_thr) suppressed[j] = 1;
        }
    }
    return keep;
}

CompareStats compare_output(const ncnn::Mat& out0, const std::vector<float>& recon) {
    const float* base = static_cast<const float*>(out0);
    const size_t count = out0.total();
    CompareStats s;
    double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double a = base[i];
        const double b = recon[i];
        const double d = std::abs(a - b);
        s.max_abs = std::max(s.max_abs, d);
        sum_abs += d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    s.mean_abs = count ? sum_abs / count : 0.0;
    s.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    return s;
}

double mean_keep_iou(const std::vector<Detection>& base, const std::vector<int>& base_keep,
                     const std::vector<Detection>& fast, const std::vector<int>& fast_keep) {
    const size_t n = std::min(base_keep.size(), fast_keep.size());
    if (n == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += box_iou(base[base_keep[i]], fast[fast_keep[i]]);
    }
    return sum / n;
}

void print_stats_json(const char* name, const Stats& s, bool comma) {
    std::cout << "    \"" << name << "\": {\"mean_ms\": " << s.mean << ", \"p50_ms\": " << s.p50
              << ", \"p95_ms\": " << s.p95 << ", \"min_ms\": " << s.min << ", \"max_ms\": " << s.max << "}";
    if (comma) std::cout << ",";
    std::cout << "\n";
}

std::string json_escape(const std::string& value) {
    std::string out;
    for (char ch : value) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    const std::string param_path = arg_value(argc, argv, "--param", "");
    const std::string bin_path = arg_value(argc, argv, "--bin", "");
    const std::string input_bin = arg_value(argc, argv, "--input-bin", "");
    const std::string meta_json = arg_value(argc, argv, "--meta-json", "");
    const std::string baseline_output = arg_value(argc, argv, "--baseline-output", "out0");
    const std::string tail_output = arg_value(argc, argv, "--tail-output", "301");
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int threads = int_arg(argc, argv, "--threads", 8);
    const int packing = int_arg(argc, argv, "--packing", 1);
    const int warmup = int_arg(argc, argv, "--warmup", 2);
    const int runs = int_arg(argc, argv, "--runs", 3);
    const int compare_limit = int_arg(argc, argv, "--compare-limit", 20);
    const int max_keep = int_arg(argc, argv, "--max-keep", 300);
    const float conf_thr = float_arg(argc, argv, "--conf", 0.25f);
    const float iou_thr = float_arg(argc, argv, "--iou", 0.45f);

    if (param_path.empty() || bin_path.empty() || input_bin.empty()) {
        std::cerr << "Usage: ncnn_tail_decode_fast --param model.param --bin model.bin --input-bin tensors.bin "
                  << "[--meta-json tensors.json --input-size 640 --threads 8 --packing 1 --warmup 2 --runs 3]\n";
        return 2;
    }

    try {
        ncnn::Net net;
        net.opt.use_vulkan_compute = false;
        net.opt.num_threads = threads;
        net.opt.use_packing_layout = packing != 0;
        if (net.load_param(param_path.c_str()) != 0) throw std::runtime_error("failed to load param");
        if (net.load_model(bin_path.c_str()) != 0) throw std::runtime_error("failed to load model");
        const std::vector<const char*>& input_names = net.input_names();
        if (input_names.empty()) throw std::runtime_error("empty model input names");

        std::vector<ncnn::Mat> inputs = read_input_tensors(input_bin, input_size);
        std::vector<TensorMeta> metas = read_meta_json(meta_json, inputs.size(), input_size);
        if (inputs.empty()) throw std::runtime_error("no input tensors");

        ncnn::Mat out0, tail;
        for (int i = 0; i < warmup; ++i) {
            ncnn::Extractor ex = net.create_extractor();
            ex.input(input_names[0], inputs[static_cast<size_t>(i) % inputs.size()]);
            ex.extract(baseline_output.c_str(), out0);
            ncnn::Extractor ex2 = net.create_extractor();
            ex2.input(input_names[0], inputs[static_cast<size_t>(i) % inputs.size()]);
            ex2.extract(tail_output.c_str(), tail);
        }

        int selected_layout = 0;
        {
            ncnn::Extractor ex = net.create_extractor();
            ex.input(input_names[0], inputs[0]);
            if (ex.extract(baseline_output.c_str(), out0) != 0) throw std::runtime_error("extract baseline failed");
            ncnn::Extractor ex2 = net.create_extractor();
            ex2.input(input_names[0], inputs[0]);
            if (ex2.extract(tail_output.c_str(), tail) != 0) throw std::runtime_error("extract tail failed");
            CompareStats a = compare_output(out0, reconstruct_out0_from_301(tail, input_size, 0));
            CompareStats b = compare_output(out0, reconstruct_out0_from_301(tail, input_size, 1));
            selected_layout = b.mean_abs < a.mean_abs ? 1 : 0;
        }

        std::vector<double> base_extract, base_decode, base_nms, base_total;
        std::vector<double> fast_extract, fast_decode, fast_nms, fast_total;
        CompareStats compare_acc;

        int compared = 0;
        for (int r = 0; r < runs; ++r) {
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto t0 = std::chrono::high_resolution_clock::now();
                ncnn::Extractor ex = net.create_extractor();
                ex.input(input_names[0], inputs[i]);
                if (ex.extract(baseline_output.c_str(), out0) != 0) throw std::runtime_error("extract baseline failed");
                auto t1 = std::chrono::high_resolution_clock::now();
                std::vector<Detection> base_det = decode_yolo_out0(out0, metas[i], conf_thr);
                auto t2 = std::chrono::high_resolution_clock::now();
                std::vector<int> base_keep = nms(base_det, iou_thr, max_keep);
                auto t3 = std::chrono::high_resolution_clock::now();

                ncnn::Extractor ex2 = net.create_extractor();
                ex2.input(input_names[0], inputs[i]);
                auto f0 = std::chrono::high_resolution_clock::now();
                if (ex2.extract(tail_output.c_str(), tail) != 0) throw std::runtime_error("extract tail failed");
                auto f1 = std::chrono::high_resolution_clock::now();
                std::vector<Detection> fast_det = fast_decode_301(tail, metas[i], input_size, selected_layout, conf_thr);
                auto f2 = std::chrono::high_resolution_clock::now();
                std::vector<int> fast_keep = nms(fast_det, iou_thr, max_keep);
                auto f3 = std::chrono::high_resolution_clock::now();

                const double be = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const double bd = std::chrono::duration<double, std::milli>(t2 - t1).count();
                const double bn = std::chrono::duration<double, std::milli>(t3 - t2).count();
                const double fe = std::chrono::duration<double, std::milli>(f1 - f0).count();
                const double fd = std::chrono::duration<double, std::milli>(f2 - f1).count();
                const double fn = std::chrono::duration<double, std::milli>(f3 - f2).count();
                base_extract.push_back(be);
                base_decode.push_back(bd);
                base_nms.push_back(bn);
                base_total.push_back(be + bd + bn);
                fast_extract.push_back(fe);
                fast_decode.push_back(fd);
                fast_nms.push_back(fn);
                fast_total.push_back(fe + fd + fn);

                if (r == 0 && compared < compare_limit) {
                    CompareStats cs = compare_output(out0, reconstruct_out0_from_301(tail, input_size, selected_layout));
                    compare_acc.max_abs = std::max(compare_acc.max_abs, cs.max_abs);
                    compare_acc.mean_abs += cs.mean_abs;
                    compare_acc.cosine += cs.cosine;
                    compare_acc.mean_keep_iou += mean_keep_iou(base_det, base_keep, fast_det, fast_keep);
                    compare_acc.mean_candidate_delta += std::abs(static_cast<double>(base_det.size()) - static_cast<double>(fast_det.size()));
                    compare_acc.mean_keep_delta += std::abs(static_cast<double>(base_keep.size()) - static_cast<double>(fast_keep.size()));
                    compare_acc.samples += 1;
                    compared += 1;
                }
            }
        }
        if (compare_acc.samples > 0) {
            compare_acc.mean_abs /= compare_acc.samples;
            compare_acc.cosine /= compare_acc.samples;
            compare_acc.mean_keep_iou /= compare_acc.samples;
            compare_acc.mean_candidate_delta /= compare_acc.samples;
            compare_acc.mean_keep_delta /= compare_acc.samples;
        }

        const Stats base_total_s = summarize(base_total);
        const Stats fast_total_s = summarize(fast_total);
        const double speedup = fast_total_s.mean > 0.0 ? base_total_s.mean / fast_total_s.mean : 0.0;

        std::cout << "{\n"
                  << "  \"param\": \"" << json_escape(param_path) << "\",\n"
                  << "  \"bin\": \"" << json_escape(bin_path) << "\",\n"
                  << "  \"input_bin\": \"" << json_escape(input_bin) << "\",\n"
                  << "  \"meta_json\": \"" << json_escape(meta_json) << "\",\n"
                  << "  \"baseline_output\": \"" << json_escape(baseline_output) << "\",\n"
                  << "  \"tail_output\": \"" << json_escape(tail_output) << "\",\n"
                  << "  \"input_size\": " << input_size << ",\n"
                  << "  \"input_samples\": " << inputs.size() << ",\n"
                  << "  \"threads\": " << threads << ",\n"
                  << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
                  << "  \"warmup\": " << warmup << ",\n"
                  << "  \"runs\": " << runs << ",\n"
                  << "  \"measurements\": " << base_total.size() << ",\n"
                  << "  \"selected_dfl_layout\": \"" << (selected_layout == 0 ? "coord_bin" : "bin_coord") << "\",\n"
                  << "  \"output_shape\": [" << out0.w << ", " << out0.h << ", " << out0.c << ", " << out0.dims << "],\n"
                  << "  \"tail_shape\": [" << tail.w << ", " << tail.h << ", " << tail.c << ", " << tail.dims << "],\n"
                  << "  \"timing\": {\n";
        print_stats_json("baseline_extract", summarize(base_extract), true);
        print_stats_json("baseline_decode", summarize(base_decode), true);
        print_stats_json("baseline_nms", summarize(base_nms), true);
        print_stats_json("baseline_total", base_total_s, true);
        print_stats_json("fast_extract", summarize(fast_extract), true);
        print_stats_json("fast_decode", summarize(fast_decode), true);
        print_stats_json("fast_nms", summarize(fast_nms), true);
        print_stats_json("fast_total", fast_total_s, false);
        std::cout << "  },\n"
                  << "  \"speedup_vs_baseline_total\": " << speedup << ",\n"
                  << "  \"compare\": {\n"
                  << "    \"samples\": " << compare_acc.samples << ",\n"
                  << "    \"max_abs\": " << compare_acc.max_abs << ",\n"
                  << "    \"mean_abs\": " << compare_acc.mean_abs << ",\n"
                  << "    \"cosine\": " << compare_acc.cosine << ",\n"
                  << "    \"mean_keep_iou\": " << compare_acc.mean_keep_iou << ",\n"
                  << "    \"mean_candidate_delta\": " << compare_acc.mean_candidate_delta << ",\n"
                  << "    \"mean_keep_delta\": " << compare_acc.mean_keep_delta << "\n"
                  << "  }\n"
                  << "}\n";
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
    return 0;
}

