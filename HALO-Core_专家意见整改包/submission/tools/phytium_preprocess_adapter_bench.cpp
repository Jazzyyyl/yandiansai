#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef PHYT_HAVE_NE10
#include <NE10.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using PreprocessFn = int (*)(const unsigned char*, int, int, int, float*);

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
};

struct DiffStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
};

struct ResizePlan {
    int new_w = 0;
    int new_h = 0;
    int left = 0;
    int top = 0;
    std::vector<int> x0;
    std::vector<int> x1;
    std::vector<float> wx;
    std::vector<int> y0;
    std::vector<int> y1;
    std::vector<float> wy;
};

std::string json_escape(const std::string& text) {
    std::ostringstream out;
    for (char ch : text) {
        switch (ch) {
        case '\\': out << "\\\\"; break;
        case '"': out << "\\\""; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default: out << ch; break;
        }
    }
    return out.str();
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end == value || parsed <= 0) return fallback;
    return static_cast<int>(parsed);
}

const char* env_str(const char* name) {
    const char* value = std::getenv(name);
    return value && *value ? value : nullptr;
}

float clampf(float value, float lo, float hi) {
    return std::max(lo, std::min(hi, value));
}

Stats summarize(std::vector<double> values) {
    Stats stats;
    if (values.empty()) return stats;
    std::sort(values.begin(), values.end());
    stats.mean_ms = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    stats.p50_ms = values[values.size() / 2];
    stats.p95_ms = values[std::min(values.size() - 1, static_cast<size_t>(values.size() * 95 / 100))];
    return stats;
}

template <typename Fn>
Stats bench(Fn&& fn, int warmup, int runs) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> values;
    values.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        values.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return summarize(std::move(values));
}

ResizePlan build_resize_plan(int width, int height, int input_size) {
    ResizePlan plan;
    const float gain = std::min(
        static_cast<float>(input_size) / static_cast<float>(height),
        static_cast<float>(input_size) / static_cast<float>(width)
    );
    plan.new_w = static_cast<int>(std::round(width * gain));
    plan.new_h = static_cast<int>(std::round(height * gain));
    const float pad_x = (input_size - plan.new_w) / 2.0f;
    const float pad_y = (input_size - plan.new_h) / 2.0f;
    plan.left = static_cast<int>(std::round(pad_x - 0.1f));
    plan.top = static_cast<int>(std::round(pad_y - 0.1f));

    const float scale_x = static_cast<float>(width) / static_cast<float>(plan.new_w);
    const float scale_y = static_cast<float>(height) / static_cast<float>(plan.new_h);
    plan.x0.resize(plan.new_w);
    plan.x1.resize(plan.new_w);
    plan.wx.resize(plan.new_w);
    plan.y0.resize(plan.new_h);
    plan.y1.resize(plan.new_h);
    plan.wy.resize(plan.new_h);
    for (int x = 0; x < plan.new_w; ++x) {
        float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        src_x = clampf(src_x, 0.0f, static_cast<float>(width - 1));
        const int x0 = static_cast<int>(std::floor(src_x));
        plan.x0[x] = x0;
        plan.x1[x] = std::min(x0 + 1, width - 1);
        plan.wx[x] = src_x - x0;
    }
    for (int y = 0; y < plan.new_h; ++y) {
        float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        src_y = clampf(src_y, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(src_y));
        plan.y0[y] = y0;
        plan.y1[y] = std::min(y0 + 1, height - 1);
        plan.wy[y] = src_y - y0;
    }
    return plan;
}

void fill_deterministic_bgr(std::vector<unsigned char>& frame, int width, int height) {
    std::mt19937 rng(20260616);
    std::uniform_int_distribution<int> noise(0, 31);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * width + x) * 3;
            frame[idx + 0] = static_cast<unsigned char>((x * 3 + y + noise(rng)) & 255);
            frame[idx + 1] = static_cast<unsigned char>((x + y * 2 + noise(rng)) & 255);
            frame[idx + 2] = static_cast<unsigned char>((x * 2 + y * 3 + noise(rng)) & 255);
        }
    }
}

void bgr_to_rgba(const std::vector<unsigned char>& bgr, std::vector<unsigned char>& rgba, int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t src = (static_cast<size_t>(y) * width + x) * 3;
            const size_t dst = (static_cast<size_t>(y) * width + x) * 4;
            rgba[dst + 0] = bgr[src + 2];
            rgba[dst + 1] = bgr[src + 1];
            rgba[dst + 2] = bgr[src + 0];
            rgba[dst + 3] = 255;
        }
    }
}

void preprocess_precompute_map_reuse_pad(
    const std::vector<unsigned char>& frame,
    int width,
    int input_size,
    const ResizePlan& plan,
    std::vector<float>& dst
) {
    const int plane = input_size * input_size;
    const float pad = 114.0f / 255.0f;
    std::fill(dst.begin(), dst.end(), pad);
    float* dst_r = dst.data();
    float* dst_g = dst.data() + plane;
    float* dst_b = dst.data() + plane * 2;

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
            const float b = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
            const float g = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            const float r = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
            const int out = (plan.top + y) * input_size + (plan.left + x);
            dst_r[out] = r / 255.0f;
            dst_g[out] = g / 255.0f;
            dst_b[out] = b / 255.0f;
        }
    }
}

void rgba_resized_to_chw(
    const std::vector<unsigned char>& resized_rgba,
    int resized_w,
    int input_size,
    const ResizePlan& plan,
    std::vector<float>& dst
) {
    const int plane = input_size * input_size;
    const float pad = 114.0f / 255.0f;
    std::fill(dst.begin(), dst.end(), pad);
    float* dst_r = dst.data();
    float* dst_g = dst.data() + plane;
    float* dst_b = dst.data() + plane * 2;
    for (int y = 0; y < plan.new_h; ++y) {
        for (int x = 0; x < plan.new_w; ++x) {
            const size_t src = (static_cast<size_t>(y) * resized_w + x) * 4;
            const int out = (plan.top + y) * input_size + (plan.left + x);
            dst_r[out] = static_cast<float>(resized_rgba[src + 0]) / 255.0f;
            dst_g[out] = static_cast<float>(resized_rgba[src + 1]) / 255.0f;
            dst_b[out] = static_cast<float>(resized_rgba[src + 2]) / 255.0f;
        }
    }
}

#ifdef PHYT_HAVE_NE10
void preprocess_ne10_resize_rgba_to_chw(
    const std::vector<unsigned char>& rgba,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    std::vector<unsigned char>& resized_rgba,
    std::vector<float>& dst
) {
    void (*resize_fn)(ne10_uint8_t*, ne10_uint32_t, ne10_uint32_t, ne10_uint8_t*, ne10_uint32_t, ne10_uint32_t, ne10_uint32_t) =
        ne10_img_resize_bilinear_rgba ? ne10_img_resize_bilinear_rgba : ne10_img_resize_bilinear_rgba_c;
    resize_fn(
        resized_rgba.data(),
        static_cast<ne10_uint32_t>(plan.new_w),
        static_cast<ne10_uint32_t>(plan.new_h),
        const_cast<ne10_uint8_t*>(rgba.data()),
        static_cast<ne10_uint32_t>(width),
        static_cast<ne10_uint32_t>(height),
        static_cast<ne10_uint32_t>(width * 4)
    );
    rgba_resized_to_chw(resized_rgba, plan.new_w, input_size, plan, dst);
}

void preprocess_ne10_resize_with_bgr2rgba(
    const std::vector<unsigned char>& frame,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    std::vector<unsigned char>& rgba,
    std::vector<unsigned char>& resized_rgba,
    std::vector<float>& dst
) {
    bgr_to_rgba(frame, rgba, width, height);
    preprocess_ne10_resize_rgba_to_chw(rgba, width, height, input_size, plan, resized_rgba, dst);
}
#endif

void fill_u8_float_pattern(std::vector<float>& src) {
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<float>((i * 37 + 17) & 255);
    }
}

void normalize_scalar_mulc(const std::vector<float>& src, std::vector<float>& dst) {
    constexpr float inv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = src[i] * inv255;
    }
}

DiffStats diff_stats(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats stats;
    if (ref.size() != got.size() || ref.empty()) return stats;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        stats.max_abs = std::max(stats.max_abs, err);
        sum += err;
    }
    stats.mean_abs = sum / ref.size();
    return stats;
}

struct VendorAdapter {
    void* handle = nullptr;
    std::string lib;
    std::string symbol;
    std::string error;
    PreprocessFn fn = nullptr;

    ~VendorAdapter() {
        if (handle) dlclose(handle);
    }
};

VendorAdapter load_adapter() {
    VendorAdapter adapter;
    const char* lib = env_str("PHYTIUM_VSIPL_PREPROCESS_LIB");
    const char* symbol = env_str("PHYTIUM_VSIPL_PREPROCESS_SYMBOL");
    if (!lib) {
        adapter.error = "PHYTIUM_VSIPL_PREPROCESS_LIB not set";
        return adapter;
    }
    adapter.lib = lib;
    adapter.symbol = symbol ? symbol : "phytium_vsipl_preprocess_bgr_chw";
    adapter.handle = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!adapter.handle) {
        adapter.error = dlerror();
        return adapter;
    }
    adapter.fn = reinterpret_cast<PreprocessFn>(dlsym(adapter.handle, adapter.symbol.c_str()));
    if (!adapter.fn) {
        adapter.error = dlerror();
    }
    return adapter;
}

void print_stats_json(const std::string& name, const Stats& stats, const DiffStats* diff = nullptr) {
    std::cout << "    \"" << json_escape(name) << "\": {";
    std::cout << "\"mean_ms\": " << stats.mean_ms
              << ", \"p50_ms\": " << stats.p50_ms
              << ", \"p95_ms\": " << stats.p95_ms;
    if (diff) {
        std::cout << ", \"max_abs_diff\": " << diff->max_abs
                  << ", \"mean_abs_diff\": " << diff->mean_abs;
    }
    std::cout << "}";
}

} // namespace

int main() {
    const int width = env_int("PHYTIUM_PREPROC_WIDTH", 1280);
    const int height = env_int("PHYTIUM_PREPROC_HEIGHT", 720);
    const int input_size = env_int("PHYTIUM_PREPROC_IMGSZ", 672);
    const int warmup = env_int("PHYTIUM_PREPROC_WARMUP", 5);
    const int runs = env_int("PHYTIUM_PREPROC_RUNS", 30);

    ResizePlan plan = build_resize_plan(width, height, input_size);
    std::vector<unsigned char> frame(static_cast<size_t>(width) * height * 3);
    std::vector<unsigned char> rgba(static_cast<size_t>(width) * height * 4);
    std::vector<unsigned char> resized_rgba(static_cast<size_t>(plan.new_w) * plan.new_h * 4);
    std::vector<float> baseline(static_cast<size_t>(input_size) * input_size * 3);
    std::vector<float> vendor_out(baseline.size());
    std::vector<float> ne10_rgba_out(baseline.size());
    std::vector<float> ne10_bgr_out(baseline.size());
    std::vector<float> normalize_src(baseline.size());
    std::vector<float> normalize_scalar_out(baseline.size());
    fill_deterministic_bgr(frame, width, height);
    bgr_to_rgba(frame, rgba, width, height);
    fill_u8_float_pattern(normalize_src);

    Stats baseline_stats = bench(
        [&]() { preprocess_precompute_map_reuse_pad(frame, width, input_size, plan, baseline); },
        warmup,
        runs
    );
    preprocess_precompute_map_reuse_pad(frame, width, input_size, plan, baseline);

    VendorAdapter adapter = load_adapter();
    bool adapter_ok = adapter.fn != nullptr;
    Stats vendor_stats;
    DiffStats vendor_diff;
    int vendor_return = -1;
    if (adapter_ok) {
        vendor_stats = bench(
            [&]() {
                vendor_return = adapter.fn(frame.data(), width, height, input_size, vendor_out.data());
            },
            warmup,
            runs
        );
        vendor_return = adapter.fn(frame.data(), width, height, input_size, vendor_out.data());
        vendor_diff = diff_stats(baseline, vendor_out);
    }

    Stats normalize_scalar_stats = bench(
        [&]() { normalize_scalar_mulc(normalize_src, normalize_scalar_out); },
        warmup,
        runs
    );
    normalize_scalar_mulc(normalize_src, normalize_scalar_out);

    bool ne10_compiled = false;
    bool ne10_ok = false;
    int ne10_init_return = -999;
    Stats ne10_rgba_stats;
    Stats ne10_bgr_stats;
    DiffStats ne10_rgba_diff;
    DiffStats ne10_bgr_diff;
#ifdef PHYT_HAVE_NE10
    ne10_compiled = true;
    ne10_init_return = ne10_init();
    ne10_ok = ne10_init_return == NE10_OK;
    if (ne10_ok) {
        ne10_rgba_stats = bench(
            [&]() {
                preprocess_ne10_resize_rgba_to_chw(rgba, width, height, input_size, plan, resized_rgba, ne10_rgba_out);
            },
            warmup,
            runs
        );
        preprocess_ne10_resize_rgba_to_chw(rgba, width, height, input_size, plan, resized_rgba, ne10_rgba_out);
        ne10_rgba_diff = diff_stats(baseline, ne10_rgba_out);

        ne10_bgr_stats = bench(
            [&]() {
                preprocess_ne10_resize_with_bgr2rgba(frame, width, height, input_size, plan, rgba, resized_rgba, ne10_bgr_out);
            },
            warmup,
            runs
        );
        preprocess_ne10_resize_with_bgr2rgba(frame, width, height, input_size, plan, rgba, resized_rgba, ne10_bgr_out);
        ne10_bgr_diff = diff_stats(baseline, ne10_bgr_out);
    }
#endif

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"config\": {"
              << "\"width\": " << width
              << ", \"height\": " << height
              << ", \"input_size\": " << input_size
              << ", \"new_w\": " << plan.new_w
              << ", \"new_h\": " << plan.new_h
              << ", \"left\": " << plan.left
              << ", \"top\": " << plan.top
              << ", \"warmup\": " << warmup
              << ", \"runs\": " << runs
              << "},\n";
    std::cout << "  \"ne10\": {"
              << "\"compiled\": " << (ne10_compiled ? "true" : "false")
              << ", \"available\": " << (ne10_ok ? "true" : "false")
              << ", \"init_return\": " << ne10_init_return
              << "},\n";
    std::cout << "  \"adapter\": {"
              << "\"lib\": \"" << json_escape(adapter.lib) << "\""
              << ", \"symbol\": \"" << json_escape(adapter.symbol) << "\""
              << ", \"error\": \"" << json_escape(adapter.error) << "\""
              << ", \"available\": " << (adapter_ok ? "true" : "false")
              << ", \"last_return\": " << vendor_return
              << "},\n";
    std::cout << "  \"benchmarks\": {\n";
    print_stats_json("precompute_map_reuse_pad", baseline_stats);
    std::cout << ",\n";
    print_stats_json("normalize_scalar_mulc", normalize_scalar_stats);
    if (adapter_ok) {
        std::cout << ",\n";
        print_stats_json("vendor_preprocess_adapter", vendor_stats, &vendor_diff);
    }
    if (ne10_ok) {
        std::cout << ",\n";
        print_stats_json("ne10_resize_rgba_to_chw", ne10_rgba_stats, &ne10_rgba_diff);
        std::cout << ",\n";
        print_stats_json("ne10_bgr_to_rgba_resize_to_chw", ne10_bgr_stats, &ne10_bgr_diff);
    }
    std::cout << "\n  }\n";
    std::cout << "}\n";
    return 0;
}

