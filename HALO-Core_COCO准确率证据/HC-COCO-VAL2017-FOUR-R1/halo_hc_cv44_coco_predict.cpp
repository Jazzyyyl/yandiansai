#include "net.h"
#include "halo_d4_video_decode.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kTensorMagic = 0x4E54454Eu;
constexpr std::array<int, 80> kCoco80To91{{
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
}};

struct Meta {
    int index = -1;
    int image_id = -1;
    int orig_h = 0;
    int orig_w = 0;
    float gain = 0.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
};

struct Candidate {
    int level = 0;
    int anchor = 0;
    int class_id = 0;
    float logit = -std::numeric_limits<float>::infinity();
};

struct Summary {
    size_t samples = 0;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
};

const char* value_after(int argc, char** argv, const char* key, const char* fallback) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::strcmp(argv[index], key) == 0) {
            return argv[index + 1];
        }
    }
    return fallback;
}

int int_after(int argc, char** argv, const char* key, int fallback) {
    return std::atoi(value_after(argc, argv, key, std::to_string(fallback).c_str()));
}

float float_after(int argc, char** argv, const char* key, float fallback) {
    return std::strtof(value_after(argc, argv, key, std::to_string(fallback).c_str()), nullptr);
}

template <typename T>
bool read_value(std::ifstream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream stream(line);
    while (std::getline(stream, field, '\t')) {
        fields.push_back(field);
    }
    return fields;
}

std::vector<Meta> read_metadata(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("failed to open metadata TSV: " + path);
    }
    std::string line;
    if (!std::getline(stream, line) || line != "index\timage_id\torig_h\torig_w\tgain\tpad_x\tpad_y") {
        throw std::runtime_error("unexpected metadata TSV header");
    }
    std::vector<Meta> rows;
    while (std::getline(stream, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> fields = split_tabs(line);
        if (fields.size() != 7) {
            throw std::runtime_error("invalid metadata TSV row");
        }
        Meta row;
        row.index = std::stoi(fields[0]);
        row.image_id = std::stoi(fields[1]);
        row.orig_h = std::stoi(fields[2]);
        row.orig_w = std::stoi(fields[3]);
        row.gain = std::stof(fields[4]);
        row.pad_x = std::stof(fields[5]);
        row.pad_y = std::stof(fields[6]);
        if (row.index != static_cast<int>(rows.size()) || row.image_id < 0 || row.orig_h <= 0 ||
            row.orig_w <= 0 || !(row.gain > 0.0f)) {
            throw std::runtime_error("metadata TSV ordering/value gate failed");
        }
        rows.push_back(row);
    }
    if (rows.empty()) {
        throw std::runtime_error("metadata TSV is empty");
    }
    return rows;
}

bool candidate_better(const Candidate& left, const Candidate& right) {
    if (left.logit != right.logit) {
        return left.logit > right.logit;
    }
    if (left.level != right.level) {
        return left.level < right.level;
    }
    if (left.anchor != right.anchor) {
        return left.anchor < right.anchor;
    }
    return left.class_id < right.class_id;
}

std::vector<halo_video::Detection> decode_multilabel(
    const ncnn::Mat& flattened,
    float confidence,
    int topk,
    int& confidence_candidates
) {
    const halo_video::LevelViews views = halo_video::split_concatenated_output(flattened);
    const float threshold = std::log(confidence / std::max(1.0f - confidence, 1e-8f));
    std::vector<Candidate> candidates;
    for (size_t level_index = 0; level_index < views.levels.size(); ++level_index) {
        const ncnn::Mat& level = views.levels[level_index];
        const halo_video::LevelSpec& spec = halo_video::kLevels[level_index];
        const int class_offset = 4 * spec.regmax + (spec.residual ? 4 : 0);
        const int anchors = level.w * level.h;
        for (int class_id = 0; class_id < halo_video::kClasses; ++class_id) {
            const ncnn::Mat channel = level.channel(class_offset + class_id);
            const float* values = static_cast<const float*>(channel);
            for (int anchor = 0; anchor < anchors; ++anchor) {
                const float logit = values[anchor];
                if (logit > threshold) {
                    candidates.push_back(Candidate{
                        static_cast<int>(level_index), anchor, class_id, logit
                    });
                }
            }
        }
    }
    confidence_candidates = static_cast<int>(candidates.size());
    std::sort(candidates.begin(), candidates.end(), candidate_better);
    if (topk > 0 && candidates.size() > static_cast<size_t>(topk)) {
        candidates.resize(static_cast<size_t>(topk));
    }
    std::vector<halo_video::Detection> detections;
    detections.reserve(candidates.size());
    for (const Candidate& candidate : candidates) {
        const ncnn::Mat& level = views.levels[static_cast<size_t>(candidate.level)];
        const halo_video::LevelSpec& spec = halo_video::kLevels[static_cast<size_t>(candidate.level)];
        halo_video::Candidate source;
        source.level = candidate.level;
        source.anchor = candidate.anchor;
        source.class_id = candidate.class_id;
        source.logit = candidate.logit;
        detections.push_back(halo_video::make_detection(
            source,
            halo_video::decode_distances_fused(level, spec, candidate.anchor)
        ));
    }
    return detections;
}

float clip(float value, float low, float high) {
    return std::max(low, std::min(value, high));
}

Summary summarize(const std::vector<double>& input) {
    if (input.empty()) {
        return Summary{};
    }
    std::vector<double> values = input;
    std::sort(values.begin(), values.end());
    auto percentile = [&](double fraction) {
        const double position = static_cast<double>(values.size() - 1) * fraction;
        const size_t lower = static_cast<size_t>(position);
        const size_t upper = std::min(lower + 1, values.size() - 1);
        const double weight = position - static_cast<double>(lower);
        return values[lower] * (1.0 - weight) + values[upper] * weight;
    };
    Summary result;
    result.samples = values.size();
    result.mean = std::accumulate(values.begin(), values.end(), 0.0) /
                  static_cast<double>(values.size());
    result.p50 = percentile(0.50);
    result.p95 = percentile(0.95);
    result.minimum = values.front();
    result.maximum = values.back();
    return result;
}

void write_summary(std::ostream& stream, const char* name, const Summary& value, bool comma) {
    stream << "    \"" << name << "\": {"
           << "\"samples\": " << value.samples << ", "
           << "\"mean_ms\": " << value.mean << ", "
           << "\"p50_ms\": " << value.p50 << ", "
           << "\"p95_ms\": " << value.p95 << ", "
           << "\"min_ms\": " << value.minimum << ", "
           << "\"max_ms\": " << value.maximum << "}"
           << (comma ? "," : "") << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string param_path = value_after(argc, argv, "--param", "");
    const std::string model_path = value_after(argc, argv, "--bin", "");
    const std::string input_path = value_after(argc, argv, "--input-bin", "");
    const std::string metadata_path = value_after(argc, argv, "--meta-tsv", "");
    const std::string predictions_path = value_after(argc, argv, "--predictions", "");
    const std::string stats_path = value_after(argc, argv, "--stats-json", "");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int packing = int_after(argc, argv, "--packing", 1);
    const int warmup = int_after(argc, argv, "--warmup", 10);
    const int limit_arg = int_after(argc, argv, "--limit", 0);
    const int topk = int_after(argc, argv, "--topk", 30000);
    const int max_keep = int_after(argc, argv, "--max-keep", 300);
    const float confidence = float_after(argc, argv, "--conf", 0.001f);
    const float iou = float_after(argc, argv, "--iou", 0.7f);

    if (param_path.empty() || model_path.empty() || input_path.empty() || metadata_path.empty() ||
        predictions_path.empty() || stats_path.empty() || input_size != 640 || threads <= 0 ||
        warmup < 0 || limit_arg < 0 || !(confidence > 0.0f && confidence < 1.0f)) {
        std::cerr << "Usage: halo_hc_cv44_coco_predict --param P --bin B --input-bin I "
                     "--meta-tsv M --predictions PRED --stats-json STATS "
                     "[--threads 8 --packing 1 --warmup 10 --limit 0 --conf 0.001 "
                     "--iou 0.7 --topk 30000 --max-keep 300]\n";
        return 2;
    }
    if (std::ifstream(predictions_path).good() || std::ifstream(stats_path).good()) {
        std::cerr << "immutable output already exists\n";
        return 3;
    }

    try {
        const std::vector<Meta> metadata = read_metadata(metadata_path);
        std::ifstream input_stream(input_path, std::ios::binary);
        if (!input_stream) {
            throw std::runtime_error("failed to open tensor stream");
        }
        uint32_t magic = 0;
        uint32_t count = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t channels = 0;
        if (!read_value(input_stream, magic) || !read_value(input_stream, count) ||
            !read_value(input_stream, width) || !read_value(input_stream, height) ||
            !read_value(input_stream, channels) || magic != kTensorMagic ||
            width != 640u || height != 640u || channels != 3u || count != metadata.size()) {
            throw std::runtime_error("NTEN header/metadata gate failed");
        }
        const std::streamoff payload_offset = input_stream.tellg();
        const int limit = limit_arg > 0 ? std::min(limit_arg, static_cast<int>(count)) : static_cast<int>(count);
        const size_t tensor_values = static_cast<size_t>(width) * height * channels;
        const std::streamsize tensor_bytes = static_cast<std::streamsize>(tensor_values * sizeof(float));

        ncnn::Net net;
        net.opt.use_vulkan_compute = false;
        net.opt.num_threads = threads;
        net.opt.use_packing_layout = packing != 0;
        if (net.load_param(param_path.c_str()) != 0 || net.load_model(model_path.c_str()) != 0) {
            throw std::runtime_error("failed to load NCNN model");
        }
        const std::vector<const char*>& input_names = net.input_names();
        const std::vector<const char*>& output_names = net.output_names();
        if (input_names.size() != 1 || std::string(input_names[0]) != "in0" ||
            output_names.size() != 1 || std::string(output_names[0]) != "out0") {
            throw std::runtime_error("unexpected model IO names");
        }

        ncnn::Mat first(static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels));
        input_stream.read(reinterpret_cast<char*>(static_cast<float*>(first)), tensor_bytes);
        if (!input_stream) {
            throw std::runtime_error("failed to read first tensor for warmup");
        }
        for (int index = 0; index < warmup; ++index) {
            ncnn::Extractor extractor = net.create_extractor();
            if (extractor.input(input_names[0], first) != 0) {
                throw std::runtime_error("warmup input failed");
            }
            ncnn::Mat output;
            if (extractor.extract(output_names[0], output) != 0) {
                throw std::runtime_error("warmup extract failed");
            }
            int passing = 0;
            std::vector<halo_video::Detection> decoded = decode_multilabel(output, confidence, topk, passing);
            (void)halo_video::nms(std::move(decoded), iou, max_keep);
        }
        input_stream.clear();
        input_stream.seekg(payload_offset);

        std::ofstream predictions(predictions_path, std::ios::binary);
        if (!predictions) {
            throw std::runtime_error("failed to create predictions JSON");
        }
        predictions << std::setprecision(std::numeric_limits<float>::max_digits10) << "[";
        bool first_prediction = true;
        size_t prediction_count = 0;
        uint64_t confidence_candidates_total = 0;
        uint64_t retained_candidates_total = 0;
        std::vector<double> inference_ms;
        std::vector<double> decode_ms;
        std::vector<double> nms_ms;
        inference_ms.reserve(static_cast<size_t>(limit));
        decode_ms.reserve(static_cast<size_t>(limit));
        nms_ms.reserve(static_cast<size_t>(limit));

        const auto run_started = std::chrono::steady_clock::now();
        for (int index = 0; index < limit; ++index) {
            ncnn::Mat tensor(static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels));
            input_stream.read(reinterpret_cast<char*>(static_cast<float*>(tensor)), tensor_bytes);
            if (!input_stream) {
                throw std::runtime_error("truncated NTEN tensor payload");
            }
            const auto start = std::chrono::steady_clock::now();
            ncnn::Extractor extractor = net.create_extractor();
            if (extractor.input(input_names[0], tensor) != 0) {
                throw std::runtime_error("formal input failed");
            }
            ncnn::Mat output;
            if (extractor.extract(output_names[0], output) != 0) {
                throw std::runtime_error("formal extract failed");
            }
            const auto inference_end = std::chrono::steady_clock::now();
            int passing = 0;
            std::vector<halo_video::Detection> decoded = decode_multilabel(output, confidence, topk, passing);
            const auto decode_end = std::chrono::steady_clock::now();
            confidence_candidates_total += static_cast<uint64_t>(passing);
            retained_candidates_total += static_cast<uint64_t>(decoded.size());
            std::vector<halo_video::Detection> kept = halo_video::nms(std::move(decoded), iou, max_keep);
            const Meta& meta = metadata[static_cast<size_t>(index)];
            for (const halo_video::Detection& source : kept) {
                const float x1 = clip((source.x1 - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w));
                const float y1 = clip((source.y1 - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h));
                const float x2 = clip((source.x2 - meta.pad_x) / meta.gain, 0.0f, static_cast<float>(meta.orig_w));
                const float y2 = clip((source.y2 - meta.pad_y) / meta.gain, 0.0f, static_cast<float>(meta.orig_h));
                const float box_width = std::max(0.0f, x2 - x1);
                const float box_height = std::max(0.0f, y2 - y1);
                if (!(box_width > 0.0f && box_height > 0.0f) || source.class_id < 0 || source.class_id >= 80) {
                    continue;
                }
                if (!first_prediction) {
                    predictions << ",";
                }
                first_prediction = false;
                predictions << "{\"image_id\":" << meta.image_id
                            << ",\"category_id\":" << kCoco80To91[static_cast<size_t>(source.class_id)]
                            << ",\"bbox\":[" << x1 << "," << y1 << "," << box_width << "," << box_height << "]"
                            << ",\"score\":" << source.score << "}";
                ++prediction_count;
            }
            const auto nms_end = std::chrono::steady_clock::now();
            inference_ms.push_back(std::chrono::duration<double, std::milli>(inference_end - start).count());
            decode_ms.push_back(std::chrono::duration<double, std::milli>(decode_end - inference_end).count());
            nms_ms.push_back(std::chrono::duration<double, std::milli>(nms_end - decode_end).count());
            if ((index + 1) % 250 == 0 || index + 1 == limit) {
                std::cerr << "processed=" << (index + 1) << "/" << limit
                          << " predictions=" << prediction_count << "\n";
            }
        }
        predictions << "]\n";
        predictions.close();
        if (!predictions) {
            throw std::runtime_error("failed while writing predictions JSON");
        }
        if (limit == static_cast<int>(count)) {
            char trailing = 0;
            if (input_stream.read(&trailing, 1)) {
                throw std::runtime_error("unexpected trailing NTEN bytes");
            }
        }
        const double elapsed_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - run_started
        ).count();

        std::ofstream stats(stats_path);
        if (!stats) {
            throw std::runtime_error("failed to create stats JSON");
        }
        stats << std::setprecision(12)
              << "{\n"
              << "  \"schema_version\": 1,\n"
              << "  \"experiment_id\": \"HC-COCO-VAL2017-FOUR-R1\",\n"
              << "  \"route\": \"current_final_hc_cv44\",\n"
              << "  \"images\": " << limit << ",\n"
              << "  \"predictions\": " << prediction_count << ",\n"
              << "  \"confidence_candidates\": " << confidence_candidates_total << ",\n"
              << "  \"retained_candidates\": " << retained_candidates_total << ",\n"
              << "  \"mean_confidence_candidates_per_image\": "
              << static_cast<double>(confidence_candidates_total) / static_cast<double>(limit) << ",\n"
              << "  \"mean_predictions_per_image\": "
              << static_cast<double>(prediction_count) / static_cast<double>(limit) << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"packing\": " << (packing ? "true" : "false") << ",\n"
              << "  \"warmup\": " << warmup << ",\n"
              << "  \"confidence\": " << confidence << ",\n"
              << "  \"iou\": " << iou << ",\n"
              << "  \"topk\": " << topk << ",\n"
              << "  \"max_keep\": " << max_keep << ",\n"
              << "  \"decoder\": \"HALO exact heterogeneous DFL; multi-label; class-aware NMS\",\n"
              << "  \"elapsed_seconds\": " << elapsed_seconds << ",\n"
              << "  \"timing\": {\n";
        write_summary(stats, "inference", summarize(inference_ms), true);
        write_summary(stats, "decode", summarize(decode_ms), true);
        write_summary(stats, "nms_scale_and_json", summarize(nms_ms), false);
        stats << "  }\n}\n";
        stats.close();
        if (!stats) {
            throw std::runtime_error("failed while writing stats JSON");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 4;
    }
    return 0;
}
