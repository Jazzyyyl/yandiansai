#include "mat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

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

struct Stats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double min = 0.0;
    double max = 0.0;
};

struct ResizePlan {
    TensorMeta meta;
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
    std::vector<int> wx_q8;
    std::vector<int> y0;
    std::vector<int> y1;
    std::vector<float> wy;
    std::vector<float> wy0;
    std::vector<size_t> y0_bytes;
    std::vector<size_t> y1_bytes;
    std::vector<int> wy_q8;
    std::vector<size_t> src00;
    std::vector<size_t> src01;
    std::vector<size_t> src10;
    std::vector<size_t> src11;
    std::vector<float> w00;
    std::vector<float> w01;
    std::vector<float> w10;
    std::vector<float> w11;
};

struct RowCacheScratch {
    std::vector<float> row0_b;
    std::vector<float> row0_g;
    std::vector<float> row0_r;
    std::vector<float> row1_b;
    std::vector<float> row1_g;
    std::vector<float> row1_r;
};

struct DiffStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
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

float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

Stats summarize(const std::vector<double>& values) {
    if (values.empty()) {
        return {};
    }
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
    plan.wx_q8.resize(plan.new_w);
    plan.y0.resize(plan.new_h);
    plan.y1.resize(plan.new_h);
    plan.wy.resize(plan.new_h);
    plan.wy0.resize(plan.new_h);
    plan.y0_bytes.resize(plan.new_h);
    plan.y1_bytes.resize(plan.new_h);
    plan.wy_q8.resize(plan.new_h);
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
        plan.wx_q8[x] = std::max(0, std::min(256, static_cast<int>(std::round(plan.wx[x] * 256.0f))));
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
        plan.wy_q8[y] = std::max(0, std::min(256, static_cast<int>(std::round(plan.wy[y] * 256.0f))));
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

void fill_padded_mat(ncnn::Mat& mat, int input_size) {
    mat = ncnn::Mat(input_size, input_size, 3);
    const float pad = 114.0f / 255.0f;
    const int plane = input_size * input_size;
    for (int c = 0; c < 3; ++c) {
        float* ch = mat.channel(c);
        std::fill(ch, ch + plane, pad);
    }
}

TensorMeta preprocess_current_scalar(const std::vector<unsigned char>& frame, int width, int height, int input_size, ncnn::Mat& mat) {
    TensorMeta meta;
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

            const float b = (1.0f - wy) * ((1.0f - wx) * p00[0] + wx * p01[0]) +
                            wy * ((1.0f - wx) * p10[0] + wx * p11[0]);
            const float g = (1.0f - wy) * ((1.0f - wx) * p00[1] + wx * p01[1]) +
                            wy * ((1.0f - wx) * p10[1] + wx * p11[1]);
            const float r = (1.0f - wy) * ((1.0f - wx) * p00[2] + wx * p01[2]) +
                            wy * ((1.0f - wx) * p10[2] + wx * p11[2]);

            const int dst = (top + y) * input_size + (left + x);
            dst_r[dst] = r / 255.0f;
            dst_g[dst] = g / 255.0f;
            dst_b[dst] = b / 255.0f;
        }
    }
    return meta;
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

void write_precomputed_roi_separable(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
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
            const int dst = row_dst + x;
            const float b0 = wx0 * p00[0] + wx * p01[0];
            const float b1 = wx0 * p10[0] + wx * p11[0];
            const float g0 = wx0 * p00[1] + wx * p01[1];
            const float g1 = wx0 * p10[1] + wx * p11[1];
            const float r0 = wx0 * p00[2] + wx * p01[2];
            const float r1 = wx0 * p10[2] + wx * p11[2];
            dst_b[dst] = (wy0 * b0 + wy * b1) * inv255;
            dst_g[dst] = (wy0 * g0 + wy * g1) * inv255;
            dst_r[dst] = (wy0 * r0 + wy * r1) * inv255;
        }
    }
}

void write_precomputed_roi_fixedpoint_q8(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    constexpr float inv_scale = 1.0f / (255.0f * 256.0f * 256.0f);

    for (int y = 0; y < plan.new_h; ++y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        const int wy = plan.wy_q8[y];
        const int wy0 = 256 - wy;
        const int row_dst = (plan.top + y) * input_size + plan.left;
        const size_t row0 = static_cast<size_t>(y0) * width * 3;
        const size_t row1 = static_cast<size_t>(y1) * width * 3;
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const int wx = plan.wx_q8[x];
            const int wx0 = 256 - wx;
            const unsigned char* p00 = &frame[row0 + static_cast<size_t>(x0) * 3];
            const unsigned char* p01 = &frame[row0 + static_cast<size_t>(x1) * 3];
            const unsigned char* p10 = &frame[row1 + static_cast<size_t>(x0) * 3];
            const unsigned char* p11 = &frame[row1 + static_cast<size_t>(x1) * 3];

            const int b0 = wx0 * static_cast<int>(p00[0]) + wx * static_cast<int>(p01[0]);
            const int b1 = wx0 * static_cast<int>(p10[0]) + wx * static_cast<int>(p11[0]);
            const int g0 = wx0 * static_cast<int>(p00[1]) + wx * static_cast<int>(p01[1]);
            const int g1 = wx0 * static_cast<int>(p10[1]) + wx * static_cast<int>(p11[1]);
            const int r0 = wx0 * static_cast<int>(p00[2]) + wx * static_cast<int>(p01[2]);
            const int r1 = wx0 * static_cast<int>(p10[2]) + wx * static_cast<int>(p11[2]);

            const int dst = row_dst + x;
            dst_b[dst] = static_cast<float>(wy0 * b0 + wy * b1) * inv_scale;
            dst_g[dst] = static_cast<float>(wy0 * g0 + wy * g1) * inv_scale;
            dst_r[dst] = static_cast<float>(wy0 * r0 + wy * r1) * inv_scale;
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

TensorMeta preprocess_precompute_map(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    fill_padded_mat(mat, input_size);
    write_precomputed_roi(frame, width, input_size, plan, mat);
    return plan.meta;
}

TensorMeta preprocess_precompute_map_fixedpoint(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    fill_padded_mat(mat, input_size);
    write_precomputed_roi_fixedpoint_q8(frame, width, input_size, plan, mat);
    return plan.meta;
}

TensorMeta preprocess_precompute_map_neon_v2(const std::vector<unsigned char>& frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    fill_padded_mat(mat, input_size);
    write_precomputed_roi_neon_v2(frame, input_size, plan, mat);
    return plan.meta;
}

TensorMeta preprocess_row_cache(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    fill_padded_mat(mat, input_size);
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    std::vector<float> row0_b(plan.new_w), row0_g(plan.new_w), row0_r(plan.new_w);
    std::vector<float> row1_b(plan.new_w), row1_g(plan.new_w), row1_r(plan.new_w);
    constexpr float inv255 = 1.0f / 255.0f;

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
        for (int x = 0; x < plan.new_w; ++x) {
            dst_b[row_dst + x] = (wy0 * row0_b[x] + wy * row1_b[x]) * inv255;
            dst_g[row_dst + x] = (wy0 * row0_g[x] + wy * row1_g[x]) * inv255;
            dst_r[row_dst + x] = (wy0 * row0_r[x] + wy * row1_r[x]) * inv255;
        }
    }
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

void ensure_row_cache_scratch(RowCacheScratch& scratch, int new_w) {
    const size_t width = static_cast<size_t>(new_w);
    if (scratch.row0_b.size() == width) {
        return;
    }
    scratch.row0_b.resize(width);
    scratch.row0_g.resize(width);
    scratch.row0_r.resize(width);
    scratch.row1_b.resize(width);
    scratch.row1_g.resize(width);
    scratch.row1_r.resize(width);
}

void write_row_cache_roi(
    const std::vector<unsigned char>& frame,
    int width,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat,
    RowCacheScratch& scratch,
    bool use_neon_store
) {
    ensure_row_cache_scratch(scratch, plan.new_w);
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
    float* row0_b = scratch.row0_b.data();
    float* row0_g = scratch.row0_g.data();
    float* row0_r = scratch.row0_r.data();
    float* row1_b = scratch.row1_b.data();
    float* row1_g = scratch.row1_g.data();
    float* row1_r = scratch.row1_r.data();
    constexpr float inv255 = 1.0f / 255.0f;

    for (int y = 0; y < plan.new_h; ++y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        const size_t row0 = static_cast<size_t>(y0) * width * 3;
        const size_t row1 = static_cast<size_t>(y1) * width * 3;
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const unsigned char* p00 = &frame[row0 + static_cast<size_t>(x0) * 3];
            const unsigned char* p01 = &frame[row0 + static_cast<size_t>(x1) * 3];
            const unsigned char* p10 = &frame[row1 + static_cast<size_t>(x0) * 3];
            const unsigned char* p11 = &frame[row1 + static_cast<size_t>(x1) * 3];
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
        if (use_neon_store) {
            blend_store_row_neon(
                row0_b, row0_g, row0_r,
                row1_b, row1_g, row1_r,
                wy0, wy, plan.new_w,
                dst_b + row_dst, dst_g + row_dst, dst_r + row_dst
            );
        } else {
            for (int x = 0; x < plan.new_w; ++x) {
                dst_b[row_dst + x] = (wy0 * row0_b[x] + wy * row1_b[x]) * inv255;
                dst_g[row_dst + x] = (wy0 * row0_g[x] + wy * row1_g[x]) * inv255;
                dst_r[row_dst + x] = (wy0 * row0_r[x] + wy * row1_r[x]) * inv255;
            }
        }
    }
}

TensorMeta preprocess_row_cache_neon(const std::vector<unsigned char>& frame, int width, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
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

TensorMeta preprocess_ncnn_resize_roi(const std::vector<unsigned char>& frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    fill_padded_mat(mat, input_size);
    ncnn::Mat resized = ncnn::Mat::from_pixels_resize(
        frame.data(),
        ncnn::Mat::PIXEL_BGR2RGB,
        plan.meta.orig_w,
        plan.meta.orig_h,
        plan.new_w,
        plan.new_h
    );
    const float norm[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
    resized.substract_mean_normalize(nullptr, norm);
    for (int c = 0; c < 3; ++c) {
        const float* src = resized.channel(c);
        float* dst = mat.channel(c);
        for (int y = 0; y < plan.new_h; ++y) {
            std::copy(src + static_cast<size_t>(y) * plan.new_w,
                      src + static_cast<size_t>(y + 1) * plan.new_w,
                      dst + static_cast<size_t>(plan.top + y) * input_size + plan.left);
        }
    }
    return plan.meta;
}

TensorMeta preprocess_variant(
    const std::string& variant,
    const std::vector<unsigned char>& frame,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    ncnn::Mat& mat
) {
    if (variant == "current_scalar") {
        return preprocess_current_scalar(frame, width, height, input_size, mat);
    }
    if (variant == "precompute_map") {
        return preprocess_precompute_map(frame, width, input_size, plan, mat);
    }
    if (variant == "precompute_map_fixedpoint") {
        return preprocess_precompute_map_fixedpoint(frame, width, input_size, plan, mat);
    }
    if (variant == "row_cache") {
        return preprocess_row_cache(frame, width, input_size, plan, mat);
    }
    if (variant == "precompute_map_reuse_pad_neon_v2") {
        return preprocess_precompute_map_neon_v2(frame, input_size, plan, mat);
    }
    if (variant == "row_cache_neon") {
        return preprocess_row_cache_neon(frame, width, input_size, plan, mat);
    }
    if (variant == "ncnn_resize_roi") {
        return preprocess_ncnn_resize_roi(frame, input_size, plan, mat);
    }
    throw std::runtime_error("unsupported preprocess variant: " + variant);
}

DiffStats compare_mat(const ncnn::Mat& a, const ncnn::Mat& b) {
    if (a.total() != b.total()) {
        throw std::runtime_error("mat size mismatch");
    }
    const float* pa = static_cast<const float*>(a);
    const float* pb = static_cast<const float*>(b);
    DiffStats s;
    s.samples = 1;
    const size_t total = a.total();
    double sum = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const double d = std::abs(static_cast<double>(pa[i]) - static_cast<double>(pb[i]));
        s.max_abs = std::max(s.max_abs, d);
        sum += d;
    }
    s.mean_abs = total ? sum / total : 0.0;
    return s;
}

void print_stats_json(const char* name, const Stats& s) {
    std::cout << "  \"" << name << "\": {"
              << "\"mean_ms\": " << s.mean << ", "
              << "\"p50_ms\": " << s.p50 << ", "
              << "\"p95_ms\": " << s.p95 << ", "
              << "\"min_ms\": " << s.min << ", "
              << "\"max_ms\": " << s.max << "}";
}

} // namespace

int main(int argc, char** argv) {
    const std::string video_path = arg_value(argc, argv, "--video", "");
    const std::string variant = arg_value(argc, argv, "--variant", "current_scalar");
    const int width = int_arg(argc, argv, "--width", 0);
    const int height = int_arg(argc, argv, "--height", 0);
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int max_frames = int_arg(argc, argv, "--max-frames", 100);

    if (video_path.empty() || width <= 0 || height <= 0 || input_size <= 0) {
        std::cerr << "Usage: ncnn_preprocess_bench --video input.mp4 --width W --height H "
                  << "[--input-size 640 --max-frames 100 "
                  << "--variant current_scalar|precompute_map|precompute_map_fixedpoint|precompute_map_reuse_pad|precompute_map_reuse_pad_rowbase|precompute_map_reuse_pad_rowbase_ptr|precompute_map_reuse_pad_scanline|precompute_map_reuse_pad_scanline4|precompute_map_reuse_pad_fixed672p21|precompute_map_reuse_pad_rowpair2|precompute_map_reuse_pad_separable|precompute_map_reuse_pad_fixedpoint|row_cache_reuse_pad|row_cache_neon_reuse_pad|precompute_map_breakdown|precompute_map_reuse_pad_breakdown|precompute_map_reuse_pad_neon_v2|row_cache|row_cache_neon|ncnn_resize_roi]\n";
        return 2;
    }
    const ResizePlan plan = build_resize_plan(width, height, input_size);
    ncnn::Mat reusable_input;
    if (variant == "precompute_map_reuse_pad" || variant == "precompute_map_reuse_pad_fixedpoint" ||
        variant == "precompute_map_reuse_pad_neon_v2" || variant == "precompute_map_reuse_pad_breakdown" ||
        variant == "row_cache_reuse_pad" || variant == "row_cache_neon_reuse_pad" ||
        variant == "precompute_map_reuse_pad_rowbase" || variant == "precompute_map_reuse_pad_rowbase_ptr" ||
        variant == "precompute_map_reuse_pad_scanline" || variant == "precompute_map_reuse_pad_scanline4" ||
        variant == "precompute_map_reuse_pad_fixed672p21" ||
        variant == "precompute_map_reuse_pad_rowpair2" || variant == "precompute_map_reuse_pad_separable") {
        fill_padded_mat(reusable_input, input_size);
    }
    RowCacheScratch row_cache_scratch;

    std::string read_cmd = "ffmpeg -nostdin -hide_banner -loglevel error -i " + shell_quote(video_path) + " ";
    if (max_frames > 0) {
        read_cmd += "-frames:v " + std::to_string(max_frames) + " ";
    }
    read_cmd += "-f rawvideo -pix_fmt bgr24 -";
    FILE* reader = popen(read_cmd.c_str(), "r");
    if (!reader) {
        std::cerr << "failed to start ffmpeg reader\n";
        return 4;
    }

    std::vector<unsigned char> frame(static_cast<size_t>(width) * height * 3);
    std::vector<double> preprocess_ms;
    std::vector<double> pad_fill_ms;
    std::vector<double> roi_write_ms;
    double checksum = 0.0;
    double mean_abs_sum = 0.0;
    double max_abs = 0.0;
    int diff_samples = 0;
    int frames = 0;
    try {
        while (max_frames <= 0 || frames < max_frames) {
            if (!read_exact(reader, frame)) {
                break;
            }
            ncnn::Mat input;
            auto t0 = std::chrono::high_resolution_clock::now();
            auto t1 = t0;
            if (variant == "precompute_map_reuse_pad") {
                write_precomputed_roi(frame, width, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_rowbase") {
                write_precomputed_roi_rowbase(frame, width, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_rowbase_ptr") {
                write_precomputed_roi_rowbase_ptr(frame, width, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_scanline") {
                write_precomputed_roi_scanline(frame, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_scanline4") {
                write_precomputed_roi_scanline4(frame, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_fixed672p21") {
                write_precomputed_roi_fixed672_period21(frame, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_rowpair2") {
                write_precomputed_roi_rowpair2(frame, width, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_separable") {
                write_precomputed_roi_separable(frame, width, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_fixedpoint") {
                write_precomputed_roi_fixedpoint_q8(frame, width, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_reuse_pad_neon_v2") {
                write_precomputed_roi_neon_v2(frame, input_size, plan, reusable_input);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "row_cache_reuse_pad") {
                write_row_cache_roi(frame, width, input_size, plan, reusable_input, row_cache_scratch, false);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "row_cache_neon_reuse_pad") {
                write_row_cache_roi(frame, width, input_size, plan, reusable_input, row_cache_scratch, true);
                input = reusable_input;
                t1 = std::chrono::high_resolution_clock::now();
            } else if (variant == "precompute_map_breakdown") {
                fill_padded_mat(input, input_size);
                auto t_fill = std::chrono::high_resolution_clock::now();
                write_precomputed_roi(frame, width, input_size, plan, input);
                auto t_roi = std::chrono::high_resolution_clock::now();
                pad_fill_ms.push_back(std::chrono::duration<double, std::milli>(t_fill - t0).count());
                roi_write_ms.push_back(std::chrono::duration<double, std::milli>(t_roi - t_fill).count());
                t1 = t_roi;
            } else if (variant == "precompute_map_reuse_pad_breakdown") {
                auto t_fill = t0;
                write_precomputed_roi(frame, width, input_size, plan, reusable_input);
                auto t_roi = std::chrono::high_resolution_clock::now();
                input = reusable_input;
                pad_fill_ms.push_back(0.0);
                roi_write_ms.push_back(std::chrono::duration<double, std::milli>(t_roi - t_fill).count());
                t1 = t_roi;
            } else {
                preprocess_variant(variant, frame, width, height, input_size, plan, input);
                t1 = std::chrono::high_resolution_clock::now();
            }
            preprocess_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (variant != "current_scalar") {
                ncnn::Mat ref;
                preprocess_current_scalar(frame, width, height, input_size, ref);
                DiffStats diff = compare_mat(ref, input);
                mean_abs_sum += diff.mean_abs;
                max_abs = std::max(max_abs, diff.max_abs);
                diff_samples += 1;
            }
            const float* ptr = static_cast<const float*>(input);
            checksum += ptr[0] + ptr[input.total() / 2] + ptr[input.total() - 1];
            ++frames;
        }
    } catch (const std::exception& exc) {
        pclose(reader);
        std::cerr << exc.what() << "\n";
        return 5;
    }
    const int reader_status = pclose(reader);
    const Stats s = summarize(preprocess_ms);
    const Stats pad_s = summarize(pad_fill_ms);
    const Stats roi_s = summarize(roi_write_ms);

    std::cout << "{\n"
              << "  \"video\": \"" << json_escape(video_path) << "\",\n"
              << "  \"variant\": \"" << json_escape(variant) << "\",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"width\": " << width << ",\n"
              << "  \"height\": " << height << ",\n"
              << "  \"max_frames\": " << max_frames << ",\n"
              << "  \"frames\": " << frames << ",\n"
              << "  \"reader_status\": " << reader_status << ",\n"
              << "  \"checksum\": " << checksum << ",\n";
    print_stats_json("preprocess", s);
    if (!pad_fill_ms.empty()) {
        std::cout << ",\n";
        print_stats_json("pad_fill", pad_s);
        std::cout << ",\n";
        print_stats_json("roi_write", roi_s);
    }
    std::cout << ",\n"
              << "  \"diff_vs_current\": {"
              << "\"samples\": " << diff_samples << ", "
              << "\"mean_abs\": " << (diff_samples ? mean_abs_sum / diff_samples : 0.0) << ", "
              << "\"max_abs\": " << max_abs << "}\n"
              << "}\n";
    return frames > 0 ? 0 : 6;
}

