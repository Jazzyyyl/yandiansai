extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t kTensorMagic = 0x4E54454Eu; // NTEN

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

struct BenchResult {
    std::string name;
    int frames = 0;
    int width = 0;
    int height = 0;
    Stats stats;
    double total_ms = 0.0;
    DiffStats diff;
    bool has_diff = false;
};

struct YuvToRgbCoeffs {
    float y_mul = 1.16438356f;
    float rv = 1.59602678f;
    float gu = -0.39176229f;
    float gv = -0.81296765f;
    float bu = 2.01723214f;
    bool full_range = false;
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

std::string arg_value(int argc, char** argv, const std::string& name, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

int int_arg(int argc, char** argv, const std::string& name, int fallback) {
    const std::string raw = arg_value(argc, argv, name, "");
    if (raw.empty()) return fallback;
    return std::atoi(raw.c_str());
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

void full_bgr_to_chw(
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

void roi_bgr_to_chw(
    const std::vector<unsigned char>& roi,
    int roi_w,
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
            const unsigned char* p = &roi[(static_cast<size_t>(y) * roi_w + x) * 3];
            const int out = (plan.top + y) * input_size + (plan.left + x);
            dst_r[out] = static_cast<float>(p[2]) / 255.0f;
            dst_g[out] = static_cast<float>(p[1]) / 255.0f;
            dst_b[out] = static_cast<float>(p[0]) / 255.0f;
        }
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

float sample_plane_bilinear(const uint8_t* data, int linesize, int width, int height, float x, float y) {
    x = clampf(x, 0.0f, static_cast<float>(width - 1));
    y = clampf(y, 0.0f, static_cast<float>(height - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, width - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float wx = x - x0;
    const float wy = y - y0;
    const float wx0 = 1.0f - wx;
    const float wy0 = 1.0f - wy;
    const uint8_t* row0 = data + static_cast<size_t>(y0) * linesize;
    const uint8_t* row1 = data + static_cast<size_t>(y1) * linesize;
    return wy0 * (wx0 * row0[x0] + wx * row0[x1]) +
           wy * (wx0 * row1[x0] + wx * row1[x1]);
}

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
    } else {
        if (c.full_range) {
            c.y_mul = 1.0f;
            c.rv = 1.402f;
            c.gu = -0.344136f;
            c.gv = -0.714136f;
            c.bu = 1.772f;
        }
    }
    return c;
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

bool is_yuv420p_format(AVPixelFormat fmt) {
    return fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P;
}

void yuv420p_direct_to_chw(
    const AVFrame* frame,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    bool centered_uv,
    std::vector<float>& dst
) {
    const AVPixelFormat fmt = static_cast<AVPixelFormat>(frame->format);
    if (!is_yuv420p_format(fmt)) {
        throw std::runtime_error("YUV420p direct path only supports yuv420p/yuvj420p frames");
    }
    const int plane = input_size * input_size;
    const float pad = 114.0f / 255.0f;
    std::fill(dst.begin(), dst.end(), pad);
    float* dst_r = dst.data();
    float* dst_g = dst.data() + plane;
    float* dst_b = dst.data() + plane * 2;

    const uint8_t* y_plane = frame->data[0];
    const uint8_t* u_plane = frame->data[1];
    const uint8_t* v_plane = frame->data[2];
    const int y_stride = frame->linesize[0];
    const int u_stride = frame->linesize[1];
    const int v_stride = frame->linesize[2];
    const int uv_w = (width + 1) / 2;
    const int uv_h = (height + 1) / 2;
    const YuvToRgbCoeffs coeffs = make_yuv_coeffs(frame);

    for (int y = 0; y < plan.new_h; ++y) {
        const int y0 = plan.y0[y];
        const int y1 = plan.y1[y];
        const float wy = plan.wy[y];
        const float wy0 = 1.0f - wy;
        const float src_y = static_cast<float>(y0) + wy;
        const float uv_src_y = centered_uv ? ((src_y + 0.5f) * 0.5f - 0.5f) : (src_y * 0.5f);
        const uint8_t* yrow0 = y_plane + static_cast<size_t>(y0) * y_stride;
        const uint8_t* yrow1 = y_plane + static_cast<size_t>(y1) * y_stride;
        for (int x = 0; x < plan.new_w; ++x) {
            const int x0 = plan.x0[x];
            const int x1 = plan.x1[x];
            const float wx = plan.wx[x];
            const float wx0 = 1.0f - wx;
            const float src_x = static_cast<float>(x0) + wx;
            const float uv_src_x = centered_uv ? ((src_x + 0.5f) * 0.5f - 0.5f) : (src_x * 0.5f);
            const float yy = wy0 * (wx0 * yrow0[x0] + wx * yrow0[x1]) +
                             wy * (wx0 * yrow1[x0] + wx * yrow1[x1]);
            const float uu = sample_plane_bilinear(u_plane, u_stride, uv_w, uv_h, uv_src_x, uv_src_y);
            const float vv = sample_plane_bilinear(v_plane, v_stride, uv_w, uv_h, uv_src_x, uv_src_y);
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            yuv_to_rgb(yy, uu, vv, coeffs, r, g, b);
            const int out = (plan.top + y) * input_size + (plan.left + x);
            dst_r[out] = r / 255.0f;
            dst_g[out] = g / 255.0f;
            dst_b[out] = b / 255.0f;
        }
    }
}

void yuv420p_direct_to_chw_nearest_uv(
    const AVFrame* frame,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    std::vector<float>& dst
) {
    const AVPixelFormat fmt = static_cast<AVPixelFormat>(frame->format);
    if (!is_yuv420p_format(fmt)) {
        throw std::runtime_error("YUV420p direct path only supports yuv420p/yuvj420p frames");
    }
    const int plane = input_size * input_size;
    const float pad = 114.0f / 255.0f;
    std::fill(dst.begin(), dst.end(), pad);
    float* dst_r = dst.data();
    float* dst_g = dst.data() + plane;
    float* dst_b = dst.data() + plane * 2;

    const uint8_t* y_plane = frame->data[0];
    const uint8_t* u_plane = frame->data[1];
    const uint8_t* v_plane = frame->data[2];
    const int y_stride = frame->linesize[0];
    const int u_stride = frame->linesize[1];
    const int v_stride = frame->linesize[2];
    const int uv_w = (width + 1) / 2;
    const int uv_h = (height + 1) / 2;
    const YuvToRgbCoeffs coeffs = make_yuv_coeffs(frame);

    for (int y = 0; y < plan.new_h; ++y) {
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
    }
}

struct FormatContext {
    AVFormatContext* fmt = nullptr;
    AVCodecContext* codec = nullptr;
    int stream_index = -1;

    ~FormatContext() {
        if (codec) avcodec_free_context(&codec);
        if (fmt) avformat_close_input(&fmt);
    }
};

FormatContext open_decoder(const std::string& video) {
    FormatContext ctx;
    if (avformat_open_input(&ctx.fmt, video.c_str(), nullptr, nullptr) < 0) {
        throw std::runtime_error("avformat_open_input failed");
    }
    if (avformat_find_stream_info(ctx.fmt, nullptr) < 0) {
        throw std::runtime_error("avformat_find_stream_info failed");
    }
    for (unsigned i = 0; i < ctx.fmt->nb_streams; ++i) {
        if (ctx.fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            ctx.stream_index = static_cast<int>(i);
            break;
        }
    }
    if (ctx.stream_index < 0) {
        throw std::runtime_error("video stream not found");
    }
    const AVCodec* decoder = avcodec_find_decoder(ctx.fmt->streams[ctx.stream_index]->codecpar->codec_id);
    if (!decoder) {
        throw std::runtime_error("avcodec_find_decoder failed");
    }
    ctx.codec = avcodec_alloc_context3(decoder);
    if (!ctx.codec) {
        throw std::runtime_error("avcodec_alloc_context3 failed");
    }
    if (avcodec_parameters_to_context(ctx.codec, ctx.fmt->streams[ctx.stream_index]->codecpar) < 0) {
        throw std::runtime_error("avcodec_parameters_to_context failed");
    }
    if (avcodec_open2(ctx.codec, decoder, nullptr) < 0) {
        throw std::runtime_error("avcodec_open2 failed");
    }
    return ctx;
}

template <typename PreprocessFn>
BenchResult run_decode_preprocess(
    const std::string& name,
    const std::string& video,
    int dst_w,
    int dst_h,
    int input_size,
    int max_frames,
    PreprocessFn&& preprocess,
    std::vector<float>* first_output,
    std::vector<std::vector<float>>* collected_outputs,
    int collect_limit
) {
    BenchResult result;
    result.name = name;
    result.width = dst_w;
    result.height = dst_h;

    FormatContext ctx = open_decoder(video);
    SwsContext* sws = sws_getContext(
        ctx.codec->width,
        ctx.codec->height,
        ctx.codec->pix_fmt,
        dst_w,
        dst_h,
        AV_PIX_FMT_BGR24,
        SWS_BILINEAR,
        nullptr,
        nullptr,
        nullptr
    );
    if (!sws) {
        throw std::runtime_error("sws_getContext failed");
    }

    AVPacket* packet = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!packet || !frame) {
        sws_freeContext(sws);
        throw std::runtime_error("failed to allocate AVPacket/AVFrame");
    }

    std::vector<unsigned char> bgr(static_cast<size_t>(dst_w) * dst_h * 3);
    uint8_t* dst_data[4] = {nullptr, nullptr, nullptr, nullptr};
    int dst_linesize[4] = {0, 0, 0, 0};
    if (av_image_fill_arrays(dst_data, dst_linesize, bgr.data(), AV_PIX_FMT_BGR24, dst_w, dst_h, 1) < 0) {
        av_frame_free(&frame);
        av_packet_free(&packet);
        sws_freeContext(sws);
        throw std::runtime_error("av_image_fill_arrays failed");
    }

    std::vector<float> tensor(static_cast<size_t>(input_size) * input_size * 3);
    std::vector<double> frame_ms;
    auto total0 = Clock::now();
    auto receive_frames = [&](bool draining) {
        while (true) {
            auto t0 = Clock::now();
            const int ret = avcodec_receive_frame(ctx.codec, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            sws_scale(sws, frame->data, frame->linesize, 0, ctx.codec->height, dst_data, dst_linesize);
            preprocess(bgr, tensor);
            auto t1 = Clock::now();
            if (!draining || max_frames <= 0 || result.frames < max_frames) {
                frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                ++result.frames;
                if (result.frames == 1 && first_output) {
                    *first_output = tensor;
                }
                if (collected_outputs && static_cast<int>(collected_outputs->size()) < collect_limit) {
                    collected_outputs->push_back(tensor);
                }
            }
            av_frame_unref(frame);
            if (max_frames > 0 && result.frames >= max_frames) break;
        }
    };

    while ((max_frames <= 0 || result.frames < max_frames) && av_read_frame(ctx.fmt, packet) >= 0) {
        if (packet->stream_index == ctx.stream_index) {
            const int ret = avcodec_send_packet(ctx.codec, packet);
            av_packet_unref(packet);
            if (ret < 0) {
                throw std::runtime_error("avcodec_send_packet failed");
            }
            receive_frames(false);
        } else {
            av_packet_unref(packet);
        }
    }
    if (max_frames <= 0 || result.frames < max_frames) {
        avcodec_send_packet(ctx.codec, nullptr);
        receive_frames(true);
    }
    auto total1 = Clock::now();

    result.total_ms = std::chrono::duration<double, std::milli>(total1 - total0).count();
    result.stats = summarize(std::move(frame_ms));
    av_frame_free(&frame);
    av_packet_free(&packet);
    sws_freeContext(sws);
    return result;
}

BenchResult run_full_bgr_sws_resize_chw(
    const std::string& video,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    int max_frames,
    std::vector<float>* first_output
) {
    BenchResult result;
    result.name = "linked_full_bgr_sws_resize_chw";
    result.width = plan.new_w;
    result.height = plan.new_h;

    FormatContext ctx = open_decoder(video);
    SwsContext* decode_sws = sws_getContext(
        ctx.codec->width,
        ctx.codec->height,
        ctx.codec->pix_fmt,
        width,
        height,
        AV_PIX_FMT_BGR24,
        SWS_BILINEAR,
        nullptr,
        nullptr,
        nullptr
    );
    SwsContext* resize_sws = sws_getContext(
        width,
        height,
        AV_PIX_FMT_BGR24,
        plan.new_w,
        plan.new_h,
        AV_PIX_FMT_BGR24,
        SWS_BILINEAR,
        nullptr,
        nullptr,
        nullptr
    );
    if (!decode_sws || !resize_sws) {
        if (decode_sws) sws_freeContext(decode_sws);
        if (resize_sws) sws_freeContext(resize_sws);
        throw std::runtime_error("sws_getContext failed");
    }

    AVPacket* packet = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!packet || !frame) {
        sws_freeContext(decode_sws);
        sws_freeContext(resize_sws);
        throw std::runtime_error("failed to allocate AVPacket/AVFrame");
    }

    std::vector<unsigned char> full_bgr(static_cast<size_t>(width) * height * 3);
    std::vector<unsigned char> roi_bgr(static_cast<size_t>(plan.new_w) * plan.new_h * 3);
    uint8_t* full_data[4] = {nullptr, nullptr, nullptr, nullptr};
    int full_linesize[4] = {0, 0, 0, 0};
    uint8_t* roi_data[4] = {nullptr, nullptr, nullptr, nullptr};
    int roi_linesize[4] = {0, 0, 0, 0};
    if (av_image_fill_arrays(full_data, full_linesize, full_bgr.data(), AV_PIX_FMT_BGR24, width, height, 1) < 0 ||
        av_image_fill_arrays(roi_data, roi_linesize, roi_bgr.data(), AV_PIX_FMT_BGR24, plan.new_w, plan.new_h, 1) < 0) {
        av_frame_free(&frame);
        av_packet_free(&packet);
        sws_freeContext(decode_sws);
        sws_freeContext(resize_sws);
        throw std::runtime_error("av_image_fill_arrays failed");
    }

    std::vector<float> tensor(static_cast<size_t>(input_size) * input_size * 3);
    std::vector<double> frame_ms;
    auto total0 = Clock::now();
    auto receive_frames = [&](bool draining) {
        while (true) {
            auto t0 = Clock::now();
            const int ret = avcodec_receive_frame(ctx.codec, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            sws_scale(decode_sws, frame->data, frame->linesize, 0, ctx.codec->height, full_data, full_linesize);
            sws_scale(resize_sws, full_data, full_linesize, 0, height, roi_data, roi_linesize);
            roi_bgr_to_chw(roi_bgr, plan.new_w, input_size, plan, tensor);
            auto t1 = Clock::now();
            if (!draining || max_frames <= 0 || result.frames < max_frames) {
                frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                ++result.frames;
                if (result.frames == 1 && first_output) {
                    *first_output = tensor;
                }
            }
            av_frame_unref(frame);
            if (max_frames > 0 && result.frames >= max_frames) break;
        }
    };

    while ((max_frames <= 0 || result.frames < max_frames) && av_read_frame(ctx.fmt, packet) >= 0) {
        if (packet->stream_index == ctx.stream_index) {
            const int ret = avcodec_send_packet(ctx.codec, packet);
            av_packet_unref(packet);
            if (ret < 0) {
                throw std::runtime_error("avcodec_send_packet failed");
            }
            receive_frames(false);
        } else {
            av_packet_unref(packet);
        }
    }
    if (max_frames <= 0 || result.frames < max_frames) {
        avcodec_send_packet(ctx.codec, nullptr);
        receive_frames(true);
    }
    auto total1 = Clock::now();

    result.total_ms = std::chrono::duration<double, std::milli>(total1 - total0).count();
    result.stats = summarize(std::move(frame_ms));
    av_frame_free(&frame);
    av_packet_free(&packet);
    sws_freeContext(decode_sws);
    sws_freeContext(resize_sws);
    return result;
}

BenchResult run_yuv420p_direct_chw(
    const std::string& name,
    const std::string& video,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    int max_frames,
    bool centered_uv,
    std::vector<float>* first_output
) {
    BenchResult result;
    result.name = name;
    result.width = plan.new_w;
    result.height = plan.new_h;

    FormatContext ctx = open_decoder(video);
    AVPacket* packet = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!packet || !frame) {
        throw std::runtime_error("failed to allocate AVPacket/AVFrame");
    }

    std::vector<float> tensor(static_cast<size_t>(input_size) * input_size * 3);
    std::vector<double> frame_ms;
    auto total0 = Clock::now();
    auto receive_frames = [&](bool draining) {
        while (true) {
            auto t0 = Clock::now();
            const int ret = avcodec_receive_frame(ctx.codec, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            yuv420p_direct_to_chw(frame, width, height, input_size, plan, centered_uv, tensor);
            auto t1 = Clock::now();
            if (!draining || max_frames <= 0 || result.frames < max_frames) {
                frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                ++result.frames;
                if (result.frames == 1 && first_output) {
                    *first_output = tensor;
                }
            }
            av_frame_unref(frame);
            if (max_frames > 0 && result.frames >= max_frames) break;
        }
    };

    while ((max_frames <= 0 || result.frames < max_frames) && av_read_frame(ctx.fmt, packet) >= 0) {
        if (packet->stream_index == ctx.stream_index) {
            const int ret = avcodec_send_packet(ctx.codec, packet);
            av_packet_unref(packet);
            if (ret < 0) {
                throw std::runtime_error("avcodec_send_packet failed");
            }
            receive_frames(false);
        } else {
            av_packet_unref(packet);
        }
    }
    if (max_frames <= 0 || result.frames < max_frames) {
        avcodec_send_packet(ctx.codec, nullptr);
        receive_frames(true);
    }
    auto total1 = Clock::now();

    result.total_ms = std::chrono::duration<double, std::milli>(total1 - total0).count();
    result.stats = summarize(std::move(frame_ms));
    av_frame_free(&frame);
    av_packet_free(&packet);
    return result;
}

BenchResult run_yuv420p_direct_nearest_uv_chw(
    const std::string& video,
    int width,
    int height,
    int input_size,
    const ResizePlan& plan,
    int max_frames,
    std::vector<float>* first_output,
    std::vector<std::vector<float>>* collected_outputs,
    int collect_limit
) {
    BenchResult result;
    result.name = "linked_yuv420p_direct_chw_nearest_uv";
    result.width = plan.new_w;
    result.height = plan.new_h;

    FormatContext ctx = open_decoder(video);
    AVPacket* packet = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!packet || !frame) {
        throw std::runtime_error("failed to allocate AVPacket/AVFrame");
    }

    std::vector<float> tensor(static_cast<size_t>(input_size) * input_size * 3);
    std::vector<double> frame_ms;
    auto total0 = Clock::now();
    auto receive_frames = [&](bool draining) {
        while (true) {
            auto t0 = Clock::now();
            const int ret = avcodec_receive_frame(ctx.codec, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            yuv420p_direct_to_chw_nearest_uv(frame, width, height, input_size, plan, tensor);
            auto t1 = Clock::now();
            if (!draining || max_frames <= 0 || result.frames < max_frames) {
                frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                ++result.frames;
                if (result.frames == 1 && first_output) {
                    *first_output = tensor;
                }
                if (collected_outputs && static_cast<int>(collected_outputs->size()) < collect_limit) {
                    collected_outputs->push_back(tensor);
                }
            }
            av_frame_unref(frame);
            if (max_frames > 0 && result.frames >= max_frames) break;
        }
    };

    while ((max_frames <= 0 || result.frames < max_frames) && av_read_frame(ctx.fmt, packet) >= 0) {
        if (packet->stream_index == ctx.stream_index) {
            const int ret = avcodec_send_packet(ctx.codec, packet);
            av_packet_unref(packet);
            if (ret < 0) {
                throw std::runtime_error("avcodec_send_packet failed");
            }
            receive_frames(false);
        } else {
            av_packet_unref(packet);
        }
    }
    if (max_frames <= 0 || result.frames < max_frames) {
        avcodec_send_packet(ctx.codec, nullptr);
        receive_frames(true);
    }
    auto total1 = Clock::now();

    result.total_ms = std::chrono::duration<double, std::milli>(total1 - total0).count();
    result.stats = summarize(std::move(frame_ms));
    av_frame_free(&frame);
    av_packet_free(&packet);
    return result;
}

void print_bench(const BenchResult& result, bool comma) {
    std::cout << "    \"" << json_escape(result.name) << "\": {"
              << "\"frames\": " << result.frames
              << ", \"width\": " << result.width
              << ", \"height\": " << result.height
              << ", \"total_ms\": " << result.total_ms
              << ", \"total_per_frame_ms\": " << (result.frames > 0 ? result.total_ms / result.frames : 0.0)
              << ", \"mean_ms\": " << result.stats.mean_ms
              << ", \"p50_ms\": " << result.stats.p50_ms
              << ", \"p95_ms\": " << result.stats.p95_ms
              << ", \"fps\": " << (result.stats.mean_ms > 0.0 ? 1000.0 / result.stats.mean_ms : 0.0);
    if (result.has_diff) {
        std::cout << ", \"max_abs_diff\": " << result.diff.max_abs
                  << ", \"mean_abs_diff\": " << result.diff.mean_abs;
    }
    std::cout << "}" << (comma ? "," : "") << "\n";
}

void write_tensor_bin(
    const std::string& path,
    int input_size,
    const std::vector<std::vector<float>>& tensors
) {
    if (path.empty()) return;
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("failed to open tensor dump: " + path);
    }
    const uint32_t magic = kTensorMagic;
    const uint32_t count = static_cast<uint32_t>(tensors.size());
    const uint32_t w = static_cast<uint32_t>(input_size);
    const uint32_t h = static_cast<uint32_t>(input_size);
    const uint32_t c = 3u;
    f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    f.write(reinterpret_cast<const char*>(&count), sizeof(count));
    f.write(reinterpret_cast<const char*>(&w), sizeof(w));
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    f.write(reinterpret_cast<const char*>(&c), sizeof(c));
    const size_t values = static_cast<size_t>(input_size) * input_size * 3;
    for (const std::vector<float>& tensor : tensors) {
        if (tensor.size() != values) {
            throw std::runtime_error("tensor dump shape mismatch");
        }
        f.write(reinterpret_cast<const char*>(tensor.data()), static_cast<std::streamsize>(values * sizeof(float)));
    }
}

void write_meta_json(const std::string& path, int width, int height, int input_size, const ResizePlan& plan) {
    if (path.empty()) return;
    const float gain = std::min(
        static_cast<float>(input_size) / static_cast<float>(height),
        static_cast<float>(input_size) / static_cast<float>(width)
    );
    const float pad_x = (input_size - plan.new_w) / 2.0f;
    const float pad_y = (input_size - plan.new_h) / 2.0f;
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("failed to open meta dump: " + path);
    }
    f << "{\n"
      << "  \"rows\": [\n"
      << "    {\"name\": \"baseline\", \"orig_w\": " << width << ", \"orig_h\": " << height
      << ", \"gain\": " << gain << ", \"pad_x\": " << pad_x << ", \"pad_y\": " << pad_y << "},\n"
      << "    {\"name\": \"yuv420p_nearest_uv\", \"orig_w\": " << width << ", \"orig_h\": " << height
      << ", \"gain\": " << gain << ", \"pad_x\": " << pad_x << ", \"pad_y\": " << pad_y << "}\n"
      << "  ]\n"
      << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string video = arg_value(argc, argv, "--video", "");
    const int width = int_arg(argc, argv, "--width", 0);
    const int height = int_arg(argc, argv, "--height", 0);
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int max_frames = int_arg(argc, argv, "--max-frames", 100);
    const std::string dump_tensor_bin = arg_value(argc, argv, "--dump-tensor-bin", "");
    const std::string dump_meta_json = arg_value(argc, argv, "--dump-meta-json", "");
    const int dump_max_pairs = int_arg(argc, argv, "--dump-max-pairs", 1);
    if (video.empty() || width <= 0 || height <= 0 || input_size <= 0) {
        std::cerr << "Usage: ffmpeg_preprocess_fusion_bench --video input.mp4 --width W --height H "
                  << "[--input-size 640 --max-frames 100]\n";
        return 2;
    }

    const ResizePlan plan = build_resize_plan(width, height, input_size);
    std::vector<float> baseline_first;
    std::vector<float> sws_first;
    std::vector<float> fused_first;
    std::vector<float> yuv_centered_first;
    std::vector<float> yuv_plain_first;
    std::vector<float> yuv_nearest_first;
    std::vector<std::vector<float>> baseline_dump;
    std::vector<std::vector<float>> yuv_nearest_dump;
    BenchResult baseline;
    BenchResult sws_resize;
    BenchResult fused;
    BenchResult yuv_centered;
    BenchResult yuv_plain;
    BenchResult yuv_nearest;
    try {
        baseline = run_decode_preprocess(
            "linked_full_bgr_precompute_chw",
            video,
            width,
            height,
            input_size,
            max_frames,
            [&](const std::vector<unsigned char>& bgr, std::vector<float>& tensor) {
                full_bgr_to_chw(bgr, width, input_size, plan, tensor);
            },
            &baseline_first,
            &baseline_dump,
            dump_max_pairs
        );
        sws_resize = run_full_bgr_sws_resize_chw(
            video,
            width,
            height,
            input_size,
            plan,
            max_frames,
            &sws_first
        );
        fused = run_decode_preprocess(
            "linked_resize_roi_bgr_to_chw",
            video,
            plan.new_w,
            plan.new_h,
            input_size,
            max_frames,
            [&](const std::vector<unsigned char>& bgr, std::vector<float>& tensor) {
                roi_bgr_to_chw(bgr, plan.new_w, input_size, plan, tensor);
            },
            &fused_first,
            nullptr,
            0
        );
        yuv_centered = run_yuv420p_direct_chw(
            "linked_yuv420p_direct_chw_centered_uv",
            video,
            width,
            height,
            input_size,
            plan,
            max_frames,
            true,
            &yuv_centered_first
        );
        yuv_plain = run_yuv420p_direct_chw(
            "linked_yuv420p_direct_chw_plain_uv",
            video,
            width,
            height,
            input_size,
            plan,
            max_frames,
            false,
            &yuv_plain_first
        );
        yuv_nearest = run_yuv420p_direct_nearest_uv_chw(
            video,
            width,
            height,
            input_size,
            plan,
            max_frames,
            &yuv_nearest_first,
            &yuv_nearest_dump,
            dump_max_pairs
        );
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 3;
    }
    sws_resize.diff = diff_stats(baseline_first, sws_first);
    sws_resize.has_diff = true;
    fused.diff = diff_stats(baseline_first, fused_first);
    fused.has_diff = true;
    yuv_centered.diff = diff_stats(baseline_first, yuv_centered_first);
    yuv_centered.has_diff = true;
    yuv_plain.diff = diff_stats(baseline_first, yuv_plain_first);
    yuv_plain.has_diff = true;
    yuv_nearest.diff = diff_stats(baseline_first, yuv_nearest_first);
    yuv_nearest.has_diff = true;
    try {
        std::vector<std::vector<float>> tensor_dump;
        const size_t pair_count = std::min(baseline_dump.size(), yuv_nearest_dump.size());
        if (pair_count > 0) {
            tensor_dump.reserve(pair_count * 2);
            for (size_t i = 0; i < pair_count; ++i) {
                tensor_dump.push_back(baseline_dump[i]);
                tensor_dump.push_back(yuv_nearest_dump[i]);
            }
        } else {
            tensor_dump = {baseline_first, yuv_nearest_first};
        }
        write_tensor_bin(dump_tensor_bin, input_size, tensor_dump);
        write_meta_json(dump_meta_json, width, height, input_size, plan);
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 4;
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n"
              << "  \"config\": {"
              << "\"video\": \"" << json_escape(video) << "\""
              << ", \"width\": " << width
              << ", \"height\": " << height
              << ", \"input_size\": " << input_size
              << ", \"new_w\": " << plan.new_w
              << ", \"new_h\": " << plan.new_h
              << ", \"left\": " << plan.left
              << ", \"top\": " << plan.top
              << ", \"max_frames\": " << max_frames
              << ", \"dump_tensor_bin\": \"" << json_escape(dump_tensor_bin) << "\""
              << ", \"dump_meta_json\": \"" << json_escape(dump_meta_json) << "\""
              << "},\n"
              << "  \"benchmarks\": {\n";
    print_bench(baseline, true);
    print_bench(sws_resize, true);
    print_bench(fused, true);
    print_bench(yuv_centered, true);
    print_bench(yuv_plain, true);
    print_bench(yuv_nearest, false);
    std::cout << "  }\n"
              << "}\n";
    return 0;
}

