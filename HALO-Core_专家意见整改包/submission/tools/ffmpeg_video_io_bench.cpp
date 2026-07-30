extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Stats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
};

struct BenchResult {
    std::string name;
    int frames = 0;
    int width = 0;
    int height = 0;
    AVPixelFormat pix_fmt = AV_PIX_FMT_NONE;
    Stats stats;
    double total_ms = 0.0;
    std::string command;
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

std::string shell_quote(const std::string& path) {
    std::string out = "'";
    for (char ch : path) {
        if (ch == '\'') out += "'\\''";
        else out += ch;
    }
    out += "'";
    return out;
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

Stats summarize(std::vector<double> values) {
    Stats stats;
    if (values.empty()) return stats;
    std::sort(values.begin(), values.end());
    stats.mean_ms = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    stats.p50_ms = values[values.size() / 2];
    stats.p95_ms = values[std::min(values.size() - 1, static_cast<size_t>(values.size() * 95 / 100))];
    return stats;
}

bool read_exact(FILE* pipe, unsigned char* dst, size_t bytes) {
    size_t remaining = bytes;
    while (remaining > 0) {
        const size_t got = std::fread(dst, 1, remaining, pipe);
        if (got == 0) return false;
        dst += got;
        remaining -= got;
    }
    return true;
}

BenchResult run_pipe_bgr24(const std::string& video, int width, int height, int max_frames) {
    BenchResult result;
    result.name = "ffmpeg_pipe_bgr24";
    result.width = width;
    result.height = height;
    result.pix_fmt = AV_PIX_FMT_BGR24;
    result.command = "ffmpeg -nostdin -hide_banner -loglevel error -i " + shell_quote(video) + " ";
    if (max_frames > 0) {
        result.command += "-frames:v " + std::to_string(max_frames) + " ";
    }
    result.command += "-f rawvideo -pix_fmt bgr24 -";

    FILE* pipe = popen(result.command.c_str(), "r");
    if (!pipe) {
        throw std::runtime_error("failed to start ffmpeg pipe reader");
    }
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    std::vector<unsigned char> frame(frame_bytes);
    std::vector<double> frame_ms;

    auto total0 = Clock::now();
    while (max_frames <= 0 || result.frames < max_frames) {
        auto t0 = Clock::now();
        if (!read_exact(pipe, frame.data(), frame.size())) break;
        auto t1 = Clock::now();
        frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        ++result.frames;
    }
    auto total1 = Clock::now();
    const int status = pclose(pipe);
    (void)status;
    result.total_ms = std::chrono::duration<double, std::milli>(total1 - total0).count();
    result.stats = summarize(std::move(frame_ms));
    return result;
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

BenchResult run_linked_decode_scale(
    const std::string& name,
    const std::string& video,
    int dst_width,
    int dst_height,
    AVPixelFormat dst_fmt,
    int max_frames
) {
    BenchResult result;
    result.name = name;
    result.width = dst_width;
    result.height = dst_height;
    result.pix_fmt = dst_fmt;

    FormatContext ctx = open_decoder(video);
    SwsContext* sws = sws_getContext(
        ctx.codec->width,
        ctx.codec->height,
        ctx.codec->pix_fmt,
        dst_width,
        dst_height,
        dst_fmt,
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
    const int dst_bytes = av_image_get_buffer_size(dst_fmt, dst_width, dst_height, 1);
    std::vector<unsigned char> dst(static_cast<size_t>(std::max(dst_bytes, 1)));
    uint8_t* dst_data[4] = {nullptr, nullptr, nullptr, nullptr};
    int dst_linesize[4] = {0, 0, 0, 0};
    if (av_image_fill_arrays(dst_data, dst_linesize, dst.data(), dst_fmt, dst_width, dst_height, 1) < 0) {
        av_frame_free(&frame);
        av_packet_free(&packet);
        sws_freeContext(sws);
        throw std::runtime_error("av_image_fill_arrays failed");
    }

    auto receive_frames = [&](std::vector<double>& frame_ms, bool draining) {
        while (true) {
            auto t0 = Clock::now();
            const int ret = avcodec_receive_frame(ctx.codec, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) {
                throw std::runtime_error("avcodec_receive_frame failed");
            }
            sws_scale(sws, frame->data, frame->linesize, 0, ctx.codec->height, dst_data, dst_linesize);
            auto t1 = Clock::now();
            if (!draining || max_frames <= 0 || result.frames < max_frames) {
                frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                ++result.frames;
            }
            av_frame_unref(frame);
            if (max_frames > 0 && result.frames >= max_frames) break;
        }
    };

    std::vector<double> frame_ms;
    auto total0 = Clock::now();
    while ((max_frames <= 0 || result.frames < max_frames) && av_read_frame(ctx.fmt, packet) >= 0) {
        if (packet->stream_index == ctx.stream_index) {
            const int ret = avcodec_send_packet(ctx.codec, packet);
            av_packet_unref(packet);
            if (ret < 0) {
                throw std::runtime_error("avcodec_send_packet failed");
            }
            receive_frames(frame_ms, false);
        } else {
            av_packet_unref(packet);
        }
    }
    if (max_frames <= 0 || result.frames < max_frames) {
        avcodec_send_packet(ctx.codec, nullptr);
        receive_frames(frame_ms, true);
    }
    auto total1 = Clock::now();

    result.total_ms = std::chrono::duration<double, std::milli>(total1 - total0).count();
    result.stats = summarize(std::move(frame_ms));
    av_frame_free(&frame);
    av_packet_free(&packet);
    sws_freeContext(sws);
    return result;
}

void print_bench(const BenchResult& result, bool comma) {
    std::cout << "    \"" << json_escape(result.name) << "\": {\n"
              << "      \"frames\": " << result.frames << ",\n"
              << "      \"width\": " << result.width << ",\n"
              << "      \"height\": " << result.height << ",\n"
              << "      \"pix_fmt\": \"" << av_get_pix_fmt_name(result.pix_fmt) << "\",\n"
              << "      \"total_ms\": " << result.total_ms << ",\n"
              << "      \"mean_ms\": " << result.stats.mean_ms << ",\n"
              << "      \"p50_ms\": " << result.stats.p50_ms << ",\n"
              << "      \"p95_ms\": " << result.stats.p95_ms << ",\n"
              << "      \"fps\": " << (result.stats.mean_ms > 0.0 ? 1000.0 / result.stats.mean_ms : 0.0) << ",\n"
              << "      \"command\": \"" << json_escape(result.command) << "\"\n"
              << "    }" << (comma ? "," : "") << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string video = arg_value(argc, argv, "--video", "");
    const int width = int_arg(argc, argv, "--width", 0);
    const int height = int_arg(argc, argv, "--height", 0);
    const int input_size = int_arg(argc, argv, "--input-size", 640);
    const int max_frames = int_arg(argc, argv, "--max-frames", 100);
    if (video.empty() || width <= 0 || height <= 0 || input_size <= 0) {
        std::cerr << "Usage: ffmpeg_video_io_bench --video input.mp4 --width W --height H "
                  << "[--input-size 640 --max-frames 100]\n";
        return 2;
    }

    const float gain = std::min(
        static_cast<float>(input_size) / static_cast<float>(height),
        static_cast<float>(input_size) / static_cast<float>(width)
    );
    const int resized_w = std::max(1, static_cast<int>(std::round(width * gain)));
    const int resized_h = std::max(1, static_cast<int>(std::round(height * gain)));

    std::vector<BenchResult> results;
    try {
        results.push_back(run_pipe_bgr24(video, width, height, max_frames));
        results.push_back(run_linked_decode_scale("linked_decode_bgr24", video, width, height, AV_PIX_FMT_BGR24, max_frames));
        results.push_back(run_linked_decode_scale("linked_decode_resize_bgr24", video, resized_w, resized_h, AV_PIX_FMT_BGR24, max_frames));
        results.push_back(run_linked_decode_scale("linked_decode_resize_rgba", video, resized_w, resized_h, AV_PIX_FMT_RGBA, max_frames));
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 3;
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n"
              << "  \"config\": {\n"
              << "    \"video\": \"" << json_escape(video) << "\",\n"
              << "    \"width\": " << width << ",\n"
              << "    \"height\": " << height << ",\n"
              << "    \"input_size\": " << input_size << ",\n"
              << "    \"resized_w\": " << resized_w << ",\n"
              << "    \"resized_h\": " << resized_h << ",\n"
              << "    \"max_frames\": " << max_frames << "\n"
              << "  },\n"
              << "  \"benchmarks\": {\n";
    for (size_t i = 0; i < results.size(); ++i) {
        print_bench(results[i], i + 1 < results.size());
    }
    std::cout << "  }\n"
              << "}\n";
    return 0;
}

