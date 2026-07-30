#include "net.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct Diff {
    double mean_abs = 0.0;
    double max_abs = 0.0;
    double cosine = 0.0;
    size_t count = 0;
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

struct YuvToRgbCoeffs {
    float y_mul = 1.16438356f;
    float rv = 1.59602678f;
    float gu = -0.39176229f;
    float gv = -0.81296765f;
    float bu = 2.01723214f;
    bool full_range = false;
};

struct FirstConvWeights {
    std::vector<float> weight;
    std::vector<float> bias;
};

struct FormatContext {
    AVFormatContext* fmt = nullptr;
    AVCodecContext* codec = nullptr;
    int stream_index = -1;
    ~FormatContext() {
        if (codec) avcodec_free_context(&codec);
        if (fmt) avformat_close_input(&fmt);
    }
};

std::string arg_value(int argc, char** argv, const std::string& key, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == key) return argv[i + 1];
    }
    return fallback;
}

int int_arg(int argc, char** argv, const std::string& key, int fallback) {
    return std::atoi(arg_value(argc, argv, key, std::to_string(fallback)).c_str());
}

float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

Stats summarize(std::vector<double> values) {
    if (values.empty()) return {};
    std::sort(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    auto pct = [&](double p) {
        const double pos = (values.size() - 1) * p;
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, values.size() - 1);
        const double frac = pos - lo;
        return values[lo] * (1.0 - frac) + values[hi] * frac;
    };
    return {sum / values.size(), pct(0.50), pct(0.95), values.front(), values.back()};
}

std::string json_escape(const std::string& text) {
    std::string out;
    for (char ch : text) {
        if (ch == '"' || ch == '\\') out.push_back('\\');
        out.push_back(ch);
    }
    return out;
}

ResizePlan build_resize_plan(int width, int height, int input_size) {
    ResizePlan plan;
    const float gain = std::min(static_cast<float>(input_size) / height, static_cast<float>(input_size) / width);
    plan.new_w = static_cast<int>(std::round(width * gain));
    plan.new_h = static_cast<int>(std::round(height * gain));
    plan.left = static_cast<int>(std::round((input_size - plan.new_w) * 0.5f - 0.1f));
    plan.top = static_cast<int>(std::round((input_size - plan.new_h) * 0.5f - 0.1f));
    const float scale_x = static_cast<float>(width) / plan.new_w;
    const float scale_y = static_cast<float>(height) / plan.new_h;
    plan.x0.resize(plan.new_w);
    plan.x1.resize(plan.new_w);
    plan.wx.resize(plan.new_w);
    plan.y0.resize(plan.new_h);
    plan.y1.resize(plan.new_h);
    plan.wy.resize(plan.new_h);
    for (int x = 0; x < plan.new_w; ++x) {
        float sx = (x + 0.5f) * scale_x - 0.5f;
        sx = clampf(sx, 0.0f, static_cast<float>(width - 1));
        const int x0 = static_cast<int>(std::floor(sx));
        plan.x0[x] = x0;
        plan.x1[x] = std::min(x0 + 1, width - 1);
        plan.wx[x] = sx - x0;
    }
    for (int y = 0; y < plan.new_h; ++y) {
        float sy = (y + 0.5f) * scale_y - 0.5f;
        sy = clampf(sy, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(sy));
        plan.y0[y] = y0;
        plan.y1[y] = std::min(y0 + 1, height - 1);
        plan.wy[y] = sy - y0;
    }
    return plan;
}

bool is_yuv420p_format(AVPixelFormat fmt) {
    return fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P;
}

YuvToRgbCoeffs make_yuv_coeffs(const AVFrame* frame) {
    YuvToRgbCoeffs c;
    c.full_range = frame->color_range == AVCOL_RANGE_JPEG || static_cast<AVPixelFormat>(frame->format) == AV_PIX_FMT_YUVJ420P;
    if (frame->colorspace == AVCOL_SPC_BT709) {
        if (c.full_range) {
            c.y_mul = 1.0f; c.rv = 1.5748f; c.gu = -0.187324f; c.gv = -0.468124f; c.bu = 1.8556f;
        } else {
            c.y_mul = 1.16438356f; c.rv = 1.79274107f; c.gu = -0.21324861f; c.gv = -0.53290933f; c.bu = 2.11240179f;
        }
    } else if (c.full_range) {
        c.y_mul = 1.0f; c.rv = 1.402f; c.gu = -0.344136f; c.gv = -0.714136f; c.bu = 1.772f;
    }
    return c;
}

void yuv_to_rgb(float y, float u, float v, const YuvToRgbCoeffs& c, float& r, float& g, float& b) {
    const float yy = c.full_range ? y : (y - 16.0f);
    const float uu = u - 128.0f;
    const float vv = v - 128.0f;
    const float ys = c.y_mul * yy;
    r = clampf(ys + c.rv * vv, 0.0f, 255.0f);
    g = clampf(ys + c.gu * uu + c.gv * vv, 0.0f, 255.0f);
    b = clampf(ys + c.bu * uu, 0.0f, 255.0f);
}

FormatContext open_decoder(const std::string& video) {
    FormatContext ctx;
    if (avformat_open_input(&ctx.fmt, video.c_str(), nullptr, nullptr) < 0) throw std::runtime_error("avformat_open_input failed");
    if (avformat_find_stream_info(ctx.fmt, nullptr) < 0) throw std::runtime_error("avformat_find_stream_info failed");
    for (unsigned i = 0; i < ctx.fmt->nb_streams; ++i) {
        if (ctx.fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            ctx.stream_index = static_cast<int>(i);
            break;
        }
    }
    if (ctx.stream_index < 0) throw std::runtime_error("video stream not found");
    const AVCodec* codec = avcodec_find_decoder(ctx.fmt->streams[ctx.stream_index]->codecpar->codec_id);
    if (!codec) throw std::runtime_error("decoder not found");
    ctx.codec = avcodec_alloc_context3(codec);
    if (!ctx.codec) throw std::runtime_error("avcodec_alloc_context3 failed");
    if (avcodec_parameters_to_context(ctx.codec, ctx.fmt->streams[ctx.stream_index]->codecpar) < 0) throw std::runtime_error("avcodec_parameters_to_context failed");
    if (avcodec_open2(ctx.codec, codec, nullptr) < 0) throw std::runtime_error("avcodec_open2 failed");
    return ctx;
}

std::vector<AVFrame*> read_yuv_frames(const std::string& video, int max_frames) {
    FormatContext ctx = open_decoder(video);
    std::vector<AVFrame*> frames;
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!pkt || !frame) throw std::runtime_error("failed to allocate ffmpeg packet/frame");
    auto drain = [&]() {
        while (frames.size() < static_cast<size_t>(max_frames)) {
            int ret = avcodec_receive_frame(ctx.codec, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) throw std::runtime_error("avcodec_receive_frame failed");
            if (!is_yuv420p_format(static_cast<AVPixelFormat>(frame->format))) {
                throw std::runtime_error("probe requires yuv420p/yuvj420p decoded frames");
            }
            frames.push_back(av_frame_clone(frame));
            av_frame_unref(frame);
        }
    };
    while (frames.size() < static_cast<size_t>(max_frames) && av_read_frame(ctx.fmt, pkt) >= 0) {
        if (pkt->stream_index == ctx.stream_index) {
            if (avcodec_send_packet(ctx.codec, pkt) < 0) throw std::runtime_error("avcodec_send_packet failed");
            drain();
        }
        av_packet_unref(pkt);
    }
    avcodec_send_packet(ctx.codec, nullptr);
    drain();
    av_frame_free(&frame);
    av_packet_free(&pkt);
    return frames;
}

FirstConvWeights read_first_conv_weights(const std::string& bin_path) {
    std::ifstream f(bin_path, std::ios::binary);
    if (!f) throw std::runtime_error("failed to open bin: " + bin_path);
    uint32_t tag = 0;
    f.read(reinterpret_cast<char*>(&tag), sizeof(tag));
    if (tag != 0u) throw std::runtime_error("first conv is expected to be raw fp32 tag=0");
    FirstConvWeights w;
    w.weight.resize(16 * 3 * 3 * 3);
    w.bias.resize(16);
    f.read(reinterpret_cast<char*>(w.weight.data()), static_cast<std::streamsize>(w.weight.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(w.bias.data()), static_cast<std::streamsize>(w.bias.size() * sizeof(float)));
    if (!f) throw std::runtime_error("failed to read first conv weights/bias");
    return w;
}

std::vector<__fp16> pack_weights_pack1to8_first(const FirstConvWeights& fw) {
    constexpr int out_c = 16;
    constexpr int in_c = 3;
    constexpr int out_pack = out_c / 8;
    std::vector<__fp16> packed(static_cast<size_t>(out_pack) * in_c * 9 * 8);
    for (int op = 0; op < out_pack; ++op) {
        for (int ic = 0; ic < in_c; ++ic) {
            for (int k = 0; k < 9; ++k) {
                __fp16* dst = packed.data() + ((static_cast<size_t>(op) * in_c + ic) * 9 + k) * 8;
                for (int lane = 0; lane < 8; ++lane) {
                    const int oc = op * 8 + lane;
                    dst[lane] = static_cast<__fp16>(fw.weight[(static_cast<size_t>(oc) * in_c + ic) * 9 + k]);
                }
            }
        }
    }
    return packed;
}

void fill_chw_from_yuv_nearest(const AVFrame* frame, int input_size, const ResizePlan& plan, ncnn::Mat& mat) {
    mat = ncnn::Mat(input_size, input_size, 3);
    const float pad = 114.0f / 255.0f;
    const int plane = input_size * input_size;
    for (int c = 0; c < 3; ++c) {
        float* ch = mat.channel(c);
        std::fill(ch, ch + plane, pad);
    }
    const int width = frame->width;
    const int height = frame->height;
    const int uv_w = (width + 1) / 2;
    const int uv_h = (height + 1) / 2;
    const uint8_t* y_plane = frame->data[0];
    const uint8_t* u_plane = frame->data[1];
    const uint8_t* v_plane = frame->data[2];
    const int y_stride = frame->linesize[0];
    const int u_stride = frame->linesize[1];
    const int v_stride = frame->linesize[2];
    const YuvToRgbCoeffs coeffs = make_yuv_coeffs(frame);
    float* dst_r = mat.channel(0);
    float* dst_g = mat.channel(1);
    float* dst_b = mat.channel(2);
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
            const float yy = wy0 * (wx0 * yrow0[x0] + wx * yrow0[x1]) + wy * (wx0 * yrow1[x0] + wx * yrow1[x1]);
            float r = 0.f, g = 0.f, b = 0.f;
            yuv_to_rgb(yy, static_cast<float>(urow[uv_x]), static_cast<float>(vrow[uv_x]), coeffs, r, g, b);
            const int out = (plan.top + y) * input_size + (plan.left + x);
            dst_r[out] = r / 255.0f;
            dst_g[out] = g / 255.0f;
            dst_b[out] = b / 255.0f;
        }
    }
}

void yuv420p_to_padded_fp16_pack1_nearest(const AVFrame* frame, int input_size, const ResizePlan& plan, std::vector<__fp16>& padded) {
    const int padded_size = input_size + 2;
    const int plane = padded_size * padded_size;
    padded.assign(static_cast<size_t>(3) * plane, static_cast<__fp16>(0.0f));
    const __fp16 pad = static_cast<__fp16>(114.0f / 255.0f);
    for (int c = 0; c < 3; ++c) {
        __fp16* ch = padded.data() + static_cast<size_t>(c) * plane;
        for (int y = 0; y < input_size; ++y) {
            std::fill(ch + static_cast<size_t>(y + 1) * padded_size + 1,
                      ch + static_cast<size_t>(y + 1) * padded_size + 1 + input_size,
                      pad);
        }
    }

    const int width = frame->width;
    const int height = frame->height;
    const int uv_w = (width + 1) / 2;
    const int uv_h = (height + 1) / 2;
    (void)height;
    const uint8_t* y_plane = frame->data[0];
    const uint8_t* u_plane = frame->data[1];
    const uint8_t* v_plane = frame->data[2];
    const int y_stride = frame->linesize[0];
    const int u_stride = frame->linesize[1];
    const int v_stride = frame->linesize[2];
    const YuvToRgbCoeffs coeffs = make_yuv_coeffs(frame);
    __fp16* dst_r = padded.data();
    __fp16* dst_g = padded.data() + plane;
    __fp16* dst_b = padded.data() + static_cast<size_t>(plane) * 2;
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
            const float yy = wy0 * (wx0 * yrow0[x0] + wx * yrow0[x1]) + wy * (wx0 * yrow1[x0] + wx * yrow1[x1]);
            float r = 0.f, g = 0.f, b = 0.f;
            yuv_to_rgb(yy, static_cast<float>(urow[uv_x]), static_cast<float>(vrow[uv_x]), coeffs, r, g, b);
            const int out = (plan.top + y + 1) * padded_size + (plan.left + x + 1);
            dst_r[out] = static_cast<__fp16>(r / 255.0f);
            dst_g[out] = static_cast<__fp16>(g / 255.0f);
            dst_b[out] = static_cast<__fp16>(b / 255.0f);
        }
    }
}

void make_input_row_nearest(const AVFrame* frame, int input_y, int input_size, const ResizePlan& plan, float* r, float* g, float* b) {
    const float pad = 114.0f / 255.0f;
    if (input_y < 0 || input_y >= input_size) {
        std::fill(r, r + input_size, 0.0f);
        std::fill(g, g + input_size, 0.0f);
        std::fill(b, b + input_size, 0.0f);
        return;
    }
    std::fill(r, r + input_size, pad);
    std::fill(g, g + input_size, pad);
    std::fill(b, b + input_size, pad);
    const int roi_y = input_y - plan.top;
    if (roi_y < 0 || roi_y >= plan.new_h) return;
    const int width = frame->width;
    const int height = frame->height;
    const int uv_w = (width + 1) / 2;
    const int uv_h = (height + 1) / 2;
    (void)height;
    const int y0 = plan.y0[roi_y];
    const int y1 = plan.y1[roi_y];
    const float wy = plan.wy[roi_y];
    const float wy0 = 1.0f - wy;
    const int uv_y = std::max(0, std::min(uv_h - 1, y0 >> 1));
    const uint8_t* yrow0 = frame->data[0] + static_cast<size_t>(y0) * frame->linesize[0];
    const uint8_t* yrow1 = frame->data[0] + static_cast<size_t>(y1) * frame->linesize[0];
    const uint8_t* urow = frame->data[1] + static_cast<size_t>(uv_y) * frame->linesize[1];
    const uint8_t* vrow = frame->data[2] + static_cast<size_t>(uv_y) * frame->linesize[2];
    const YuvToRgbCoeffs coeffs = make_yuv_coeffs(frame);
    for (int x = 0; x < plan.new_w; ++x) {
        const int input_x = plan.left + x;
        if (input_x < 0 || input_x >= input_size) continue;
        const int x0 = plan.x0[x];
        const int x1 = plan.x1[x];
        const float wx = plan.wx[x];
        const float wx0 = 1.0f - wx;
        const int uv_x = std::max(0, std::min(uv_w - 1, x0 >> 1));
        const float yy = wy0 * (wx0 * yrow0[x0] + wx * yrow0[x1]) + wy * (wx0 * yrow1[x0] + wx * yrow1[x1]);
        float rr = 0.f, gg = 0.f, bb = 0.f;
        yuv_to_rgb(yy, static_cast<float>(urow[uv_x]), static_cast<float>(vrow[uv_x]), coeffs, rr, gg, bb);
        r[input_x] = rr / 255.0f;
        g[input_x] = gg / 255.0f;
        b[input_x] = bb / 255.0f;
    }
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

void custom_chw_blob2(const ncnn::Mat& input, const FirstConvWeights& fw, std::vector<float>& out) {
    const int in_size = input.w;
    const int out_w = 320;
    const int out_h = 320;
    const int out_c = 16;
    const int plane_out = out_w * out_h;
    out.assign(static_cast<size_t>(out_c) * plane_out, 0.0f);
    const float* ch[3] = {input.channel(0), input.channel(1), input.channel(2)};
#pragma omp parallel for schedule(static)
    for (int oc = 0; oc < out_c; ++oc) {
        float* dst = out.data() + static_cast<size_t>(oc) * plane_out;
        for (int oy = 0; oy < out_h; ++oy) {
            for (int ox = 0; ox < out_w; ++ox) {
                float sum = fw.bias[oc];
                for (int ic = 0; ic < 3; ++ic) {
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = oy * 2 + ky - 1;
                        if (iy < 0 || iy >= in_size) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = ox * 2 + kx - 1;
                            if (ix < 0 || ix >= in_size) continue;
                            const size_t wi = ((static_cast<size_t>(oc) * 3 + ic) * 3 + ky) * 3 + kx;
                            sum += fw.weight[wi] * ch[ic][iy * in_size + ix];
                        }
                    }
                }
                dst[oy * out_w + ox] = silu(sum);
            }
        }
    }
}

void fused_yuv_blob2_rowcache(const AVFrame* frame, int input_size, const ResizePlan& plan, const FirstConvWeights& fw, std::vector<float>& out) {
    const int out_w = 320;
    const int out_h = 320;
    const int out_c = 16;
    const int plane_out = out_w * out_h;
    out.assign(static_cast<size_t>(out_c) * plane_out, 0.0f);
#pragma omp parallel
    {
        std::vector<float> rows_r(3 * input_size);
        std::vector<float> rows_g(3 * input_size);
        std::vector<float> rows_b(3 * input_size);
#pragma omp for schedule(static)
        for (int oy = 0; oy < out_h; ++oy) {
            for (int ky = 0; ky < 3; ++ky) {
                const int iy = oy * 2 + ky - 1;
                make_input_row_nearest(frame, iy, input_size, plan,
                                       rows_r.data() + ky * input_size,
                                       rows_g.data() + ky * input_size,
                                       rows_b.data() + ky * input_size);
            }
            for (int ox = 0; ox < out_w; ++ox) {
                for (int oc = 0; oc < out_c; ++oc) {
                    float sum = fw.bias[oc];
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = ox * 2 + kx - 1;
                            if (ix < 0 || ix >= input_size) continue;
                            const float vals[3] = {
                                rows_r[ky * input_size + ix],
                                rows_g[ky * input_size + ix],
                                rows_b[ky * input_size + ix],
                            };
                            for (int ic = 0; ic < 3; ++ic) {
                                const size_t wi = ((static_cast<size_t>(oc) * 3 + ic) * 3 + ky) * 3 + kx;
                                sum += fw.weight[wi] * vals[ic];
                            }
                        }
                    }
                    out[static_cast<size_t>(oc) * plane_out + oy * out_w + ox] = silu(sum);
                }
            }
        }
    }
}

void conv3x3s2_pack1to8_bias_silu_fp16_direct(const __fp16* input, const __fp16* weights, const float* bias, std::vector<float>& out, int threads) {
    constexpr int padded_size = 642;
    constexpr int in_c = 3;
    constexpr int out_c = 16;
    constexpr int out_w = 320;
    constexpr int out_h = 320;
    constexpr int out_pack = out_c / 8;
    constexpr int in_pixels = padded_size * padded_size;
    constexpr int out_pixels = out_w * out_h;
    out.assign(static_cast<size_t>(out_c) * out_pixels, 0.0f);

#pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int op = 0; op < out_pack; ++op) {
        for (int oy = 0; oy < out_h; ++oy) {
            for (int ox0 = 0; ox0 < out_w; ox0 += 4) {
                const int remain = std::min(4, out_w - ox0);
                float16x8_t acc0 = vld1q_f16(reinterpret_cast<const __fp16*>(bias) + op * 8);
                float16x8_t acc1 = acc0;
                float16x8_t acc2 = acc0;
                float16x8_t acc3 = acc0;
                for (int ic = 0; ic < in_c; ++ic) {
                    const __fp16* in_base = input + static_cast<size_t>(ic) * in_pixels;
                    const __fp16* w_base = weights + (static_cast<size_t>(op) * in_c + ic) * 9 * 8;
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = oy * 2 + ky;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int k = ky * 3 + kx;
                            const int ix0 = ox0 * 2 + kx;
                            const float16x8_t wv = vld1q_f16(w_base + k * 8);
                            const __fp16* p0 = in_base + static_cast<size_t>(iy) * padded_size + ix0;
                            acc0 = vfmaq_f16(acc0, wv, vdupq_n_f16(p0[0]));
                            if (remain > 1) acc1 = vfmaq_f16(acc1, wv, vdupq_n_f16(p0[2]));
                            if (remain > 2) acc2 = vfmaq_f16(acc2, wv, vdupq_n_f16(p0[4]));
                            if (remain > 3) acc3 = vfmaq_f16(acc3, wv, vdupq_n_f16(p0[6]));
                        }
                    }
                }
                __fp16 tmp[32];
                vst1q_f16(tmp, acc0);
                if (remain > 1) vst1q_f16(tmp + 8, acc1);
                if (remain > 2) vst1q_f16(tmp + 16, acc2);
                if (remain > 3) vst1q_f16(tmp + 24, acc3);
                for (int r = 0; r < remain; ++r) {
                    const int ox = ox0 + r;
                    for (int lane = 0; lane < 8; ++lane) {
                        const int oc = op * 8 + lane;
                        out[static_cast<size_t>(oc) * out_pixels + oy * out_w + ox] = silu(static_cast<float>(tmp[r * 8 + lane]));
                    }
                }
            }
        }
    }
}

void fused_yuv_blob2_fp16_direct(const AVFrame* frame, int input_size, const ResizePlan& plan,
                                 const std::vector<__fp16>& packed_weights, const FirstConvWeights& fw,
                                 std::vector<__fp16>& padded, std::vector<float>& out, int threads) {
    yuv420p_to_padded_fp16_pack1_nearest(frame, input_size, plan, padded);
    conv3x3s2_pack1to8_bias_silu_fp16_direct(padded.data(), packed_weights.data(), fw.bias.data(), out, threads);
}

std::vector<float> flatten_ncnn_mat(const ncnn::Mat& mat) {
    std::vector<float> out(mat.total() * static_cast<size_t>(mat.elempack));
    const float* ptr = reinterpret_cast<const float*>(static_cast<const void*>(mat));
    std::copy(ptr, ptr + out.size(), out.begin());
    return out;
}

Diff diff_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    d.count = std::min(a.size(), b.size());
    if (a.size() != b.size() || d.count == 0) {
        d.mean_abs = d.max_abs = 1e30;
        return d;
    }
    double sum = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < d.count; ++i) {
        const double x = a[i], y = b[i];
        const double e = std::fabs(x - y);
        sum += e;
        d.max_abs = std::max(d.max_abs, e);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    d.mean_abs = sum / d.count;
    d.cosine = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    return d;
}

int extract_blob2(ncnn::Net& net, const ncnn::Mat& input, ncnn::Mat& blob2) {
    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input("in0", input);
    if (ret != 0) return ret;
    return ex.extract("2", blob2);
}

void print_stats_json(const char* key, const Stats& s, bool comma) {
    std::cout << "  \"" << key << "\": {\"mean_ms\": " << s.mean_ms
              << ", \"p50_ms\": " << s.p50_ms
              << ", \"p95_ms\": " << s.p95_ms
              << ", \"min_ms\": " << s.min_ms
              << ", \"max_ms\": " << s.max_ms << "}" << (comma ? "," : "") << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string param = arg_value(argc, argv, "--param", "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param");
    const std::string bin = arg_value(argc, argv, "--bin", "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin");
    const std::string video = arg_value(argc, argv, "--video", "");
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int frames_arg = int_arg(argc, argv, "--frames", 20);
    const int warmup = int_arg(argc, argv, "--warmup", 1);
    const int runs = int_arg(argc, argv, "--runs", 3);
    const int threads = int_arg(argc, argv, "--threads", 8);
    if (video.empty()) {
        std::cerr << "Usage: first_layer_blob2_fusion_probe --video input.mp4 [--param model.param --bin model.bin]\n";
        return 2;
    }

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    FirstConvWeights fw = read_first_conv_weights(bin);
    const std::vector<__fp16> packed_fw = pack_weights_pack1to8_first(fw);
    std::vector<AVFrame*> frames = read_yuv_frames(video, frames_arg);
    if (frames.empty()) {
        std::cerr << "no yuv420p frames decoded\n";
        return 3;
    }
    const ResizePlan plan = build_resize_plan(frames[0]->width, frames[0]->height, input_size);

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = true;
    if (net.load_param(param.c_str()) != 0 || net.load_model(bin.c_str()) != 0) {
        std::cerr << "failed to load ncnn model\n";
        return 4;
    }

    std::vector<ncnn::Mat> inputs(frames.size());
    std::vector<std::vector<float>> ncnn_blob2(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        fill_chw_from_yuv_nearest(frames[i], input_size, plan, inputs[i]);
        ncnn::Mat tap;
        if (extract_blob2(net, inputs[i], tap) != 0) {
            std::cerr << "failed to extract blob2\n";
            return 5;
        }
        ncnn_blob2[i] = flatten_ncnn_mat(tap);
    }

    std::vector<float> custom_chw;
    std::vector<float> fused_yuv;
    std::vector<__fp16> padded_fp16;
    std::vector<float> fused_fp16_direct;
    custom_chw_blob2(inputs[0], fw, custom_chw);
    fused_yuv_blob2_rowcache(frames[0], input_size, plan, fw, fused_yuv);
    fused_yuv_blob2_fp16_direct(frames[0], input_size, plan, packed_fw, fw, padded_fp16, fused_fp16_direct, threads);
    const Diff chw_diff = diff_vectors(ncnn_blob2[0], custom_chw);
    const Diff fused_diff = diff_vectors(ncnn_blob2[0], fused_yuv);
    const Diff fp16_direct_diff = diff_vectors(ncnn_blob2[0], fused_fp16_direct);

    std::vector<double> chw_times;
    std::vector<double> fused_times;
    std::vector<double> fp16_direct_times;
    for (int i = 0; i < warmup; ++i) {
        custom_chw_blob2(inputs[0], fw, custom_chw);
        fused_yuv_blob2_rowcache(frames[0], input_size, plan, fw, fused_yuv);
        fused_yuv_blob2_fp16_direct(frames[0], input_size, plan, packed_fw, fw, padded_fp16, fused_fp16_direct, threads);
    }
    for (int r = 0; r < runs; ++r) {
        for (size_t i = 0; i < frames.size(); ++i) {
            auto t0 = Clock::now();
            custom_chw_blob2(inputs[i], fw, custom_chw);
            auto t1 = Clock::now();
            fused_yuv_blob2_rowcache(frames[i], input_size, plan, fw, fused_yuv);
            auto t2 = Clock::now();
            fused_yuv_blob2_fp16_direct(frames[i], input_size, plan, packed_fw, fw, padded_fp16, fused_fp16_direct, threads);
            auto t3 = Clock::now();
            chw_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            fused_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            fp16_direct_times.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        }
    }
    const Stats chw_stats = summarize(chw_times);
    const Stats fused_stats = summarize(fused_times);
    const Stats fp16_direct_stats = summarize(fp16_direct_times);

    std::cout << "{\n"
              << "  \"param\": \"" << json_escape(param) << "\",\n"
              << "  \"bin\": \"" << json_escape(bin) << "\",\n"
              << "  \"video\": \"" << json_escape(video) << "\",\n"
              << "  \"frames\": " << frames.size() << ",\n"
              << "  \"input_size\": " << input_size << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"plan\": {\"new_w\": " << plan.new_w << ", \"new_h\": " << plan.new_h
              << ", \"left\": " << plan.left << ", \"top\": " << plan.top << "},\n"
              << "  \"chw_vs_ncnn_diff\": {\"count\": " << chw_diff.count << ", \"mean_abs\": " << chw_diff.mean_abs
              << ", \"max_abs\": " << chw_diff.max_abs << ", \"cosine\": " << chw_diff.cosine << "},\n"
              << "  \"fused_yuv_vs_ncnn_diff\": {\"count\": " << fused_diff.count << ", \"mean_abs\": " << fused_diff.mean_abs
              << ", \"max_abs\": " << fused_diff.max_abs << ", \"cosine\": " << fused_diff.cosine << "},\n";
    std::cout << "  \"fused_yuv_fp16_direct_vs_ncnn_diff\": {\"count\": " << fp16_direct_diff.count << ", \"mean_abs\": " << fp16_direct_diff.mean_abs
              << ", \"max_abs\": " << fp16_direct_diff.max_abs << ", \"cosine\": " << fp16_direct_diff.cosine << "},\n";
    print_stats_json("custom_chw_blob2", chw_stats, true);
    print_stats_json("fused_yuv_blob2", fused_stats, true);
    print_stats_json("fused_yuv_fp16_direct_blob2", fp16_direct_stats, false);
    std::cout << "}\n";

    for (AVFrame* f : frames) av_frame_free(&f);
    return 0;
}

