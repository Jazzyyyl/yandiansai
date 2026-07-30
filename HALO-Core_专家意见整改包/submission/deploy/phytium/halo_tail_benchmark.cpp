#include "net.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HALO_HAS_NEON 1
#else
#define HALO_HAS_NEON 0
#endif

namespace {

constexpr uint32_t kTensorMagic = 0x4E54454Eu;  // NTEN
constexpr int kInputSize = 640;
constexpr int kClasses = 80;
constexpr float kDecodedRange = 15.0f;
constexpr float kResidualAlpha = 0.5f;

enum class Stage { D1 = 1, D2 = 2, D3 = 3, D4 = 4, D5 = 5 };

struct LevelSpec {
    int regmax;
    bool residual;
    int stride;
};

constexpr std::array<LevelSpec, 3> kLevels{{
    {12, true, 8},
    {12, true, 16},
    {16, false, 32},
}};

struct Candidate {
    int level = 0;
    int anchor = 0;
    int class_id = 0;
    float logit = -std::numeric_limits<float>::infinity();
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;
    int level = 0;
    int anchor = 0;
};

struct DecodeResult {
    std::vector<Detection> detections;
    int confidence_candidates = 0;
    int retained_candidates = 0;
    int dfl_decodes = 0;
};

struct SampleOutputs {
    ncnn::Mat owner;
    std::array<ncnn::Mat, 3> levels;
};

struct Stats {
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    double cv_percent = 0.0;
    size_t samples = 0;
};

struct Correctness {
    int reference_detections = 0;
    int candidate_detections = 0;
    int matched = 0;
    int missing = 0;
    int extra = 0;
    int class_mismatches = 0;
    double mean_iou = 1.0;
    double minimum_iou = 1.0;
    double max_abs_box_error = 0.0;
    double max_abs_score_error = 0.0;
    bool passed = true;
};

struct StageSummary {
    Stage stage = Stage::D1;
    Stats tail_only;
    Stats model_tail;
    double mean_confidence_candidates = 0.0;
    double mean_retained_candidates = 0.0;
    double mean_dfl_decodes = 0.0;
    double mean_kept = 0.0;
    Correctness correctness;
};

std::string arg_value(int argc, char** argv, const char* key, const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int int_arg(int argc, char** argv, const char* key, int fallback) {
    return std::stoi(arg_value(argc, argv, key, std::to_string(fallback)));
}

float float_arg(int argc, char** argv, const char* key, float fallback) {
    return std::stof(arg_value(argc, argv, key, std::to_string(fallback)));
}

const char* stage_name(Stage stage) {
    switch (stage) {
        case Stage::D1: return "HC-D1";
        case Stage::D2: return "HC-D2";
        case Stage::D3: return "HC-D3";
        case Stage::D4: return "HC-D4";
        case Stage::D5: return "HC-D5";
    }
    return "UNKNOWN";
}

const char* stage_change(Stage stage) {
    switch (stage) {
        case Stage::D1: return "K12/K12/K16 scalar reference with bounded residual";
        case Stage::D2: return "classification-first filtering and streaming top-k";
        case Stage::D3: return "fused exact softmax, expectation, residual, and distance recovery";
        case Stage::D4: return "AArch64 NEON four-anchor classification and exact DFL fusion";
        case Stage::D5: return "NEON bit-exp DFL approximation behind an IoU gate";
    }
    return "";
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

Stats summarize(const std::vector<double>& raw) {
    Stats out;
    if (raw.empty()) {
        return out;
    }
    std::vector<double> values = raw;
    std::sort(values.begin(), values.end());
    out.samples = values.size();
    out.mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    out.median = values[values.size() / 2];
    const size_t p95_index = std::min(values.size() - 1, static_cast<size_t>(std::ceil(values.size() * 0.95) - 1));
    out.p95 = values[p95_index];
    out.minimum = values.front();
    out.maximum = values.back();
    double variance = 0.0;
    for (double value : values) {
        const double delta = value - out.mean;
        variance += delta * delta;
    }
    variance /= values.size();
    out.cv_percent = out.mean > 0.0 ? std::sqrt(variance) / out.mean * 100.0 : 0.0;
    return out;
}

std::vector<ncnn::Mat> read_input_tensors(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("failed to open tensor input: " + path);
    }
    uint32_t magic = 0;
    uint32_t count = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    stream.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    stream.read(reinterpret_cast<char*>(&count), sizeof(count));
    stream.read(reinterpret_cast<char*>(&width), sizeof(width));
    stream.read(reinterpret_cast<char*>(&height), sizeof(height));
    stream.read(reinterpret_cast<char*>(&channels), sizeof(channels));
    if (!stream || magic != kTensorMagic || width != kInputSize || height != kInputSize || channels != 3) {
        throw std::runtime_error("input tensor header mismatch");
    }
    const size_t elements = static_cast<size_t>(width) * height * channels;
    std::vector<ncnn::Mat> inputs;
    inputs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ncnn::Mat input(static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels));
        stream.read(reinterpret_cast<char*>(static_cast<float*>(input)), elements * sizeof(float));
        if (!stream) {
            throw std::runtime_error("truncated input tensor payload");
        }
        inputs.push_back(input);
    }
    return inputs;
}

float level_value(const ncnn::Mat& level, int channel, int anchor) {
    const ncnn::Mat view = level.channel(channel);
    return static_cast<const float*>(view)[anchor];
}

void validate_level(const ncnn::Mat& level, int index) {
    const LevelSpec& spec = kLevels[static_cast<size_t>(index)];
    const int expected_channels = 4 * spec.regmax + (spec.residual ? 4 : 0) + kClasses;
    const int expected_side = kInputSize / spec.stride;
    if (level.dims != 3 || level.elempack != 1 || level.c != expected_channels || level.w != expected_side || level.h != expected_side) {
        std::ostringstream message;
        message << "HALO output " << index << " mismatch: dims=" << level.dims << " c=" << level.c
                << " h=" << level.h << " w=" << level.w << " elempack=" << level.elempack;
        throw std::runtime_error(message.str());
    }
}

SampleOutputs infer(
    ncnn::Net& net,
    const ncnn::Mat& input,
    bool concatenated_output,
    const std::string& concatenated_output_name
) {
    SampleOutputs outputs;
    ncnn::Extractor extractor = net.create_extractor();
    if (extractor.input("in0", input) != 0) {
        throw std::runtime_error("failed to bind NCNN input in0");
    }
    if (concatenated_output) {
        ncnn::Mat flattened;
        if (extractor.extract(concatenated_output_name.c_str(), flattened) != 0) {
            throw std::runtime_error("failed to extract concatenated output " + concatenated_output_name);
        }
        constexpr size_t expected_elements = 132u * 80u * 80u + 132u * 40u * 40u + 144u * 20u * 20u;
        if (flattened.dims != 1 || flattened.elempack != 1 || flattened.total() != expected_elements) {
            throw std::runtime_error("concatenated HALO output shape mismatch");
        }
        // Retain the concatenated allocation and expose three zero-copy views.
        outputs.owner = flattened;
        float* base = static_cast<float*>(outputs.owner);
        outputs.levels[0] = ncnn::Mat(80, 80, 132, base, 4u, 1);
        base += 132 * 80 * 80;
        outputs.levels[1] = ncnn::Mat(40, 40, 132, base, 4u, 1);
        base += 132 * 40 * 40;
        outputs.levels[2] = ncnn::Mat(20, 20, 144, base, 4u, 1);
        for (size_t i = 0; i < outputs.levels.size(); ++i) {
            validate_level(outputs.levels[i], static_cast<int>(i));
        }
        return outputs;
    }
    constexpr std::array<const char*, 3> names{{"out0", "out1", "out2"}};
    for (size_t i = 0; i < names.size(); ++i) {
        if (extractor.extract(names[i], outputs.levels[i]) != 0) {
            throw std::runtime_error(std::string("failed to extract ") + names[i]);
        }
        validate_level(outputs.levels[i], static_cast<int>(i));
    }
    return outputs;
}

float exact_sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

float fast_exp_scalar(float value) {
    value = std::max(-10.0f, std::min(0.0f, value));
    const int32_t bits = static_cast<int32_t>(12102203.0f * value + 1065353216.0f);
    float output = 0.0f;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

#if HALO_HAS_NEON
float32x4_t fast_exp4(float32x4_t value) {
    value = vmaxq_f32(vminq_f32(value, vdupq_n_f32(0.0f)), vdupq_n_f32(-10.0f));
    const float32x4_t bit_values = vmlaq_n_f32(vdupq_n_f32(1065353216.0f), value, 12102203.0f);
    return vreinterpretq_f32_s32(vcvtq_s32_f32(bit_values));
}
#endif

void best_class_scalar(const ncnn::Mat& level, const LevelSpec& spec, int anchor, float& best, int& class_id) {
    const int offset = 4 * spec.regmax + (spec.residual ? 4 : 0);
    best = -std::numeric_limits<float>::infinity();
    class_id = 0;
    for (int c = 0; c < kClasses; ++c) {
        const float value = level_value(level, offset + c, anchor);
        if (value > best) {
            best = value;
            class_id = c;
        }
    }
}

#if HALO_HAS_NEON
void best_class4(const ncnn::Mat& level, const LevelSpec& spec, int anchor, float best[4], int class_ids[4]) {
    const int offset = 4 * spec.regmax + (spec.residual ? 4 : 0);
    float32x4_t maximum = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int32x4_t classes = vdupq_n_s32(0);
    for (int c = 0; c < kClasses; ++c) {
        const ncnn::Mat view = level.channel(offset + c);
        const float32x4_t values = vld1q_f32(static_cast<const float*>(view) + anchor);
        const uint32x4_t mask = vcgtq_f32(values, maximum);
        maximum = vbslq_f32(mask, values, maximum);
        classes = vbslq_s32(mask, vdupq_n_s32(c), classes);
    }
    vst1q_f32(best, maximum);
    vst1q_s32(class_ids, classes);
}
#endif

bool candidate_better(const Candidate& left, const Candidate& right) {
    if (left.logit != right.logit) {
        return left.logit > right.logit;
    }
    if (left.level != right.level) {
        return left.level < right.level;
    }
    return left.anchor < right.anchor;
}

struct MinCandidateHeap {
    bool operator()(const Candidate& left, const Candidate& right) const {
        return candidate_better(left, right);
    }
};

std::vector<Candidate> scan_candidates(const SampleOutputs& outputs, Stage stage, float logit_threshold, int topk, int& passing) {
    std::priority_queue<Candidate, std::vector<Candidate>, MinCandidateHeap> heap;
    std::vector<Candidate> all;
    passing = 0;
    for (size_t level_index = 0; level_index < outputs.levels.size(); ++level_index) {
        const ncnn::Mat& level = outputs.levels[level_index];
        const LevelSpec& spec = kLevels[level_index];
        const int anchors = level.w * level.h;
        int anchor = 0;
#if HALO_HAS_NEON
        if (stage >= Stage::D4) {
            for (; anchor + 4 <= anchors; anchor += 4) {
                float best[4];
                int classes[4];
                best_class4(level, spec, anchor, best, classes);
                for (int lane = 0; lane < 4; ++lane) {
                    if (best[lane] < logit_threshold) {
                        continue;
                    }
                    ++passing;
                    Candidate candidate{static_cast<int>(level_index), anchor + lane, classes[lane], best[lane]};
                    if (topk <= 0) {
                        all.push_back(candidate);
                    } else if (static_cast<int>(heap.size()) < topk) {
                        heap.push(candidate);
                    } else if (candidate_better(candidate, heap.top())) {
                        heap.pop();
                        heap.push(candidate);
                    }
                }
            }
        }
#endif
        for (; anchor < anchors; ++anchor) {
            float best = 0.0f;
            int class_id = 0;
            best_class_scalar(level, spec, anchor, best, class_id);
            if (best < logit_threshold) {
                continue;
            }
            ++passing;
            Candidate candidate{static_cast<int>(level_index), anchor, class_id, best};
            if (topk <= 0) {
                all.push_back(candidate);
            } else if (static_cast<int>(heap.size()) < topk) {
                heap.push(candidate);
            } else if (candidate_better(candidate, heap.top())) {
                heap.pop();
                heap.push(candidate);
            }
        }
    }
    if (topk > 0) {
        all.reserve(heap.size());
        while (!heap.empty()) {
            all.push_back(heap.top());
            heap.pop();
        }
    }
    std::sort(all.begin(), all.end(), candidate_better);
    return all;
}

std::array<float, 4> decode_distances_reference(const ncnn::Mat& level, const LevelSpec& spec, int anchor) {
    std::array<float, 4> distances{};
    const float step = kDecodedRange / static_cast<float>(spec.regmax - 1);
    for (int coordinate = 0; coordinate < 4; ++coordinate) {
        std::array<float, 16> exponentials{};
        float maximum = -std::numeric_limits<float>::infinity();
        for (int bin = 0; bin < spec.regmax; ++bin) {
            maximum = std::max(maximum, level_value(level, coordinate * spec.regmax + bin, anchor));
        }
        float sum = 0.0f;
        for (int bin = 0; bin < spec.regmax; ++bin) {
            exponentials[static_cast<size_t>(bin)] = std::exp(level_value(level, coordinate * spec.regmax + bin, anchor) - maximum);
            sum += exponentials[static_cast<size_t>(bin)];
        }
        float expectation = 0.0f;
        for (int bin = 0; bin < spec.regmax; ++bin) {
            const float probability = exponentials[static_cast<size_t>(bin)] / sum;
            expectation += probability * (step * static_cast<float>(bin));
        }
        if (spec.residual) {
            const float residual = level_value(level, 4 * spec.regmax + coordinate, anchor);
            expectation += kResidualAlpha * step * std::tanh(residual);
        }
        distances[static_cast<size_t>(coordinate)] = std::max(0.0f, expectation);
    }
    return distances;
}

std::array<float, 4> decode_distances_fused(const ncnn::Mat& level, const LevelSpec& spec, int anchor, bool fast_exp) {
    std::array<float, 4> distances{};
    const float step = kDecodedRange / static_cast<float>(spec.regmax - 1);
    for (int coordinate = 0; coordinate < 4; ++coordinate) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (int bin = 0; bin < spec.regmax; ++bin) {
            maximum = std::max(maximum, level_value(level, coordinate * spec.regmax + bin, anchor));
        }
        float sum = 0.0f;
        float weighted = 0.0f;
        for (int bin = 0; bin < spec.regmax; ++bin) {
            const float shifted = level_value(level, coordinate * spec.regmax + bin, anchor) - maximum;
            const float value = fast_exp ? fast_exp_scalar(shifted) : std::exp(shifted);
            sum += value;
            weighted += value * (step * static_cast<float>(bin));
        }
        float expectation = weighted / sum;
        if (spec.residual) {
            const float residual = level_value(level, 4 * spec.regmax + coordinate, anchor);
            expectation += kResidualAlpha * step * std::tanh(residual);
        }
        distances[static_cast<size_t>(coordinate)] = std::max(0.0f, expectation);
    }
    return distances;
}

Detection make_detection(const Candidate& candidate, const std::array<float, 4>& distances) {
    const LevelSpec& spec = kLevels[static_cast<size_t>(candidate.level)];
    const int side = kInputSize / spec.stride;
    const int grid_x = candidate.anchor % side;
    const int grid_y = candidate.anchor / side;
    const float anchor_x = static_cast<float>(grid_x) + 0.5f;
    const float anchor_y = static_cast<float>(grid_y) + 0.5f;
    Detection detection;
    // Match the training/validation path: NMS sees unbounded decoded boxes.
    // Clipping belongs after NMS when detections are scaled to the source image.
    detection.x1 = (anchor_x - distances[0]) * spec.stride;
    detection.y1 = (anchor_y - distances[1]) * spec.stride;
    detection.x2 = (anchor_x + distances[2]) * spec.stride;
    detection.y2 = (anchor_y + distances[3]) * spec.stride;
    detection.score = exact_sigmoid(candidate.logit);
    detection.class_id = candidate.class_id;
    detection.level = candidate.level;
    detection.anchor = candidate.anchor;
    return detection;
}

#if HALO_HAS_NEON
void decode_four_neon(
    const ncnn::Mat& level,
    const LevelSpec& spec,
    const std::array<Candidate, 4>& candidates,
    bool fast_exp,
    std::array<Detection, 4>& detections
) {
    float distances[4][4]{};
    const float step = kDecodedRange / static_cast<float>(spec.regmax - 1);
    for (int coordinate = 0; coordinate < 4; ++coordinate) {
        float32x4_t maximum = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        for (int bin = 0; bin < spec.regmax; ++bin) {
            float gathered[4];
            const ncnn::Mat channel = level.channel(coordinate * spec.regmax + bin);
            const float* values = static_cast<const float*>(channel);
            for (int lane = 0; lane < 4; ++lane) {
                gathered[lane] = values[candidates[static_cast<size_t>(lane)].anchor];
            }
            maximum = vmaxq_f32(maximum, vld1q_f32(gathered));
        }
        float32x4_t sum = vdupq_n_f32(0.0f);
        float32x4_t weighted = vdupq_n_f32(0.0f);
        for (int bin = 0; bin < spec.regmax; ++bin) {
            float gathered[4];
            const ncnn::Mat channel = level.channel(coordinate * spec.regmax + bin);
            const float* values = static_cast<const float*>(channel);
            for (int lane = 0; lane < 4; ++lane) {
                gathered[lane] = values[candidates[static_cast<size_t>(lane)].anchor];
            }
            const float32x4_t shifted = vsubq_f32(vld1q_f32(gathered), maximum);
            float32x4_t exponential;
            if (fast_exp) {
                exponential = fast_exp4(shifted);
            } else {
                float shifted_values[4];
                float exact_values[4];
                vst1q_f32(shifted_values, shifted);
                for (int lane = 0; lane < 4; ++lane) {
                    exact_values[lane] = std::exp(shifted_values[lane]);
                }
                exponential = vld1q_f32(exact_values);
            }
            sum = vaddq_f32(sum, exponential);
            weighted = vmlaq_n_f32(weighted, exponential, step * static_cast<float>(bin));
        }
        float values[4];
        vst1q_f32(values, vdivq_f32(weighted, sum));
        for (int lane = 0; lane < 4; ++lane) {
            float value = values[lane];
            if (spec.residual) {
                value += kResidualAlpha * step * std::tanh(level_value(
                    level,
                    4 * spec.regmax + coordinate,
                    candidates[static_cast<size_t>(lane)].anchor
                ));
            }
            distances[lane][coordinate] = std::max(0.0f, value);
        }
    }
    for (int lane = 0; lane < 4; ++lane) {
        const std::array<float, 4> lane_distances{{
            distances[lane][0], distances[lane][1], distances[lane][2], distances[lane][3]
        }};
        detections[static_cast<size_t>(lane)] = make_detection(candidates[static_cast<size_t>(lane)], lane_distances);
    }
}
#endif

DecodeResult decode_stage(const SampleOutputs& outputs, Stage stage, float confidence, int topk) {
    const float logit_threshold = std::log(confidence / std::max(1.0f - confidence, 1e-8f));
    DecodeResult result;
    if (stage == Stage::D1) {
        for (size_t level_index = 0; level_index < outputs.levels.size(); ++level_index) {
            const ncnn::Mat& level = outputs.levels[level_index];
            const LevelSpec& spec = kLevels[level_index];
            const int anchors = level.w * level.h;
            for (int anchor = 0; anchor < anchors; ++anchor) {
                const std::array<float, 4> distances = decode_distances_reference(level, spec, anchor);
                ++result.dfl_decodes;
                float best = 0.0f;
                int class_id = 0;
                best_class_scalar(level, spec, anchor, best, class_id);
                if (best >= logit_threshold) {
                    ++result.confidence_candidates;
                    Candidate candidate{static_cast<int>(level_index), anchor, class_id, best};
                    result.detections.push_back(make_detection(candidate, distances));
                }
            }
        }
        result.retained_candidates = result.confidence_candidates;
        return result;
    }

    int passing = 0;
    std::vector<Candidate> candidates = scan_candidates(outputs, stage, logit_threshold, topk, passing);
    result.confidence_candidates = passing;
    result.retained_candidates = static_cast<int>(candidates.size());
    result.dfl_decodes = static_cast<int>(candidates.size());
    result.detections.reserve(candidates.size());

#if HALO_HAS_NEON
    if (stage >= Stage::D4) {
        for (size_t level_index = 0; level_index < outputs.levels.size(); ++level_index) {
            std::vector<Candidate> level_candidates;
            for (const Candidate& candidate : candidates) {
                if (candidate.level == static_cast<int>(level_index)) {
                    level_candidates.push_back(candidate);
                }
            }
            size_t index = 0;
            for (; index + 4 <= level_candidates.size(); index += 4) {
                std::array<Candidate, 4> group{{
                    level_candidates[index], level_candidates[index + 1], level_candidates[index + 2], level_candidates[index + 3]
                }};
                std::array<Detection, 4> decoded;
                decode_four_neon(outputs.levels[level_index], kLevels[level_index], group, stage == Stage::D5, decoded);
                result.detections.insert(result.detections.end(), decoded.begin(), decoded.end());
            }
            for (; index < level_candidates.size(); ++index) {
                const Candidate& candidate = level_candidates[index];
                const std::array<float, 4> distances = decode_distances_fused(
                    outputs.levels[level_index], kLevels[level_index], candidate.anchor, stage == Stage::D5
                );
                result.detections.push_back(make_detection(candidate, distances));
            }
        }
        return result;
    }
#endif

    for (const Candidate& candidate : candidates) {
        const ncnn::Mat& level = outputs.levels[static_cast<size_t>(candidate.level)];
        const LevelSpec& spec = kLevels[static_cast<size_t>(candidate.level)];
        const std::array<float, 4> distances = stage == Stage::D2
            ? decode_distances_reference(level, spec, candidate.anchor)
            : decode_distances_fused(level, spec, candidate.anchor, false);
        result.detections.push_back(make_detection(candidate, distances));
    }
    return result;
}

float intersection_over_union(const Detection& left, const Detection& right) {
    const float x1 = std::max(left.x1, right.x1);
    const float y1 = std::max(left.y1, right.y1);
    const float x2 = std::min(left.x2, right.x2);
    const float y2 = std::min(left.y2, right.y2);
    const float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float left_area = std::max(0.0f, left.x2 - left.x1) * std::max(0.0f, left.y2 - left.y1);
    const float right_area = std::max(0.0f, right.x2 - right.x1) * std::max(0.0f, right.y2 - right.y1);
    return intersection / (left_area + right_area - intersection + 1e-7f);
}

std::vector<Detection> nms(
    std::vector<Detection> detections,
    float threshold,
    int max_keep,
    bool class_agnostic
) {
    std::sort(detections.begin(), detections.end(), [](const Detection& left, const Detection& right) {
        if (left.score != right.score) {
            return left.score > right.score;
        }
        if (left.level != right.level) {
            return left.level < right.level;
        }
        return left.anchor < right.anchor;
    });
    std::vector<unsigned char> suppressed(detections.size(), 0);
    std::vector<Detection> kept;
    kept.reserve(std::min(static_cast<int>(detections.size()), max_keep));
    for (size_t i = 0; i < detections.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        kept.push_back(detections[i]);
        if (static_cast<int>(kept.size()) >= max_keep) {
            break;
        }
        for (size_t j = i + 1; j < detections.size(); ++j) {
            const bool comparable = class_agnostic || detections[i].class_id == detections[j].class_id;
            if (!suppressed[j] && comparable && intersection_over_union(detections[i], detections[j]) > threshold) {
                suppressed[j] = 1;
            }
        }
    }
    return kept;
}

Correctness compare_detections(
    const std::vector<std::vector<Detection>>& references,
    const std::vector<std::vector<Detection>>& candidates
) {
    Correctness result;
    double iou_sum = 0.0;
    result.minimum_iou = 1.0;
    for (size_t sample = 0; sample < references.size(); ++sample) {
        const auto& reference = references[sample];
        const auto& candidate = candidates[sample];
        result.reference_detections += static_cast<int>(reference.size());
        result.candidate_detections += static_cast<int>(candidate.size());
        std::vector<unsigned char> used(candidate.size(), 0);
        for (const Detection& expected : reference) {
            int match = -1;
            for (size_t j = 0; j < candidate.size(); ++j) {
                if (!used[j] && candidate[j].level == expected.level && candidate[j].anchor == expected.anchor) {
                    match = static_cast<int>(j);
                    break;
                }
            }
            if (match < 0) {
                ++result.missing;
                continue;
            }
            used[static_cast<size_t>(match)] = 1;
            const Detection& actual = candidate[static_cast<size_t>(match)];
            ++result.matched;
            if (actual.class_id != expected.class_id) {
                ++result.class_mismatches;
            }
            const double iou = intersection_over_union(expected, actual);
            iou_sum += iou;
            result.minimum_iou = std::min(result.minimum_iou, iou);
            result.max_abs_box_error = std::max({
                result.max_abs_box_error,
                std::fabs(static_cast<double>(expected.x1 - actual.x1)),
                std::fabs(static_cast<double>(expected.y1 - actual.y1)),
                std::fabs(static_cast<double>(expected.x2 - actual.x2)),
                std::fabs(static_cast<double>(expected.y2 - actual.y2)),
            });
            result.max_abs_score_error = std::max(
                result.max_abs_score_error,
                std::fabs(static_cast<double>(expected.score - actual.score))
            );
        }
        for (unsigned char value : used) {
            result.extra += value ? 0 : 1;
        }
    }
    result.mean_iou = result.matched > 0 ? iou_sum / result.matched : 1.0;
    result.passed = result.missing == 0 && result.extra == 0 && result.class_mismatches == 0 && result.mean_iou >= 0.99;
    return result;
}

std::string stats_json(const Stats& stats) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(6)
           << "{\"samples\":" << stats.samples
           << ",\"mean_ms\":" << stats.mean
           << ",\"median_ms\":" << stats.median
           << ",\"p95_ms\":" << stats.p95
           << ",\"min_ms\":" << stats.minimum
           << ",\"max_ms\":" << stats.maximum
           << ",\"cv_percent\":" << stats.cv_percent
           << ",\"fps_from_mean\":" << (stats.mean > 0.0 ? 1000.0 / stats.mean : 0.0)
           << "}";
    return output.str();
}

std::string correctness_json(const Correctness& value) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(9)
           << "{\"reference_detections\":" << value.reference_detections
           << ",\"candidate_detections\":" << value.candidate_detections
           << ",\"matched\":" << value.matched
           << ",\"missing\":" << value.missing
           << ",\"extra\":" << value.extra
           << ",\"class_mismatches\":" << value.class_mismatches
           << ",\"mean_iou\":" << value.mean_iou
           << ",\"minimum_iou\":" << value.minimum_iou
           << ",\"max_abs_box_error\":" << value.max_abs_box_error
           << ",\"max_abs_score_error\":" << value.max_abs_score_error
           << ",\"passed\":" << (value.passed ? "true" : "false")
           << "}";
    return output.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string param_path = arg_value(argc, argv, "--param");
        const std::string bin_path = arg_value(argc, argv, "--bin");
        const std::string input_path = arg_value(argc, argv, "--inputs");
        const std::string output_path = arg_value(argc, argv, "--output");
        const std::string dump_packed_path = arg_value(argc, argv, "--dump-packed");
        if (param_path.empty() || bin_path.empty() || input_path.empty()) {
            throw std::runtime_error("required: --param MODEL.param --bin MODEL.bin --inputs TENSORS.bin [--output report.json]");
        }
        const int threads = int_arg(argc, argv, "--threads", 8);
        const int packing = int_arg(argc, argv, "--packing", 1);
        const bool pool_allocator = int_arg(argc, argv, "--pool-allocator", 0) != 0;
        const int warmup = int_arg(argc, argv, "--warmup", 5);
        const int tail_repeats = int_arg(argc, argv, "--tail-repeats", 10);
        const int model_tail_repeats = int_arg(argc, argv, "--model-tail-repeats", 1);
        const int topk = int_arg(argc, argv, "--topk", 1000);
        const int max_keep = int_arg(argc, argv, "--max-keep", 300);
        const bool class_agnostic_nms = int_arg(argc, argv, "--agnostic-nms", 0) != 0;
        const float confidence = float_arg(argc, argv, "--conf", 0.25f);
        const float nms_iou = float_arg(argc, argv, "--iou", 0.7f);
        const std::string output_mode = arg_value(argc, argv, "--output-mode", "concat");
        if (output_mode != "concat" && output_mode != "separate") {
            throw std::runtime_error("--output-mode must be concat or separate");
        }
        const bool concatenated_output = output_mode == "concat";
        const std::string concatenated_output_name = arg_value(argc, argv, "--concat-output", "out0");
        const std::string precision = arg_value(argc, argv, "--precision", "fp32");
        if (precision != "fp32" && precision != "default") {
            throw std::runtime_error("--precision must be fp32 or default");
        }

        std::vector<ncnn::Mat> inputs = read_input_tensors(input_path);
        if (inputs.empty()) {
            throw std::runtime_error("input tensor set is empty");
        }

        ncnn::UnlockedPoolAllocator blob_pool_allocator;
        ncnn::PoolAllocator workspace_pool_allocator;
        blob_pool_allocator.set_size_compare_ratio(0.0f);
        workspace_pool_allocator.set_size_compare_ratio(0.0f);

        ncnn::Net net;
        net.opt.num_threads = threads;
        net.opt.use_packing_layout = packing != 0;
        if (pool_allocator) {
            net.opt.blob_allocator = &blob_pool_allocator;
            net.opt.workspace_allocator = &workspace_pool_allocator;
        }
        if (precision == "fp32") {
            net.opt.use_fp16_packed = false;
            net.opt.use_fp16_storage = false;
            net.opt.use_fp16_arithmetic = false;
            net.opt.use_bf16_storage = false;
        }
        if (net.load_param(param_path.c_str()) != 0 || net.load_model(bin_path.c_str()) != 0) {
            throw std::runtime_error("failed to load NCNN param/bin");
        }

        for (int i = 0; i < warmup; ++i) {
            (void)infer(
                net,
                inputs[static_cast<size_t>(i) % inputs.size()],
                concatenated_output,
                concatenated_output_name
            );
        }

        std::vector<SampleOutputs> cached;
        std::vector<double> model_times;
        cached.reserve(inputs.size());
        model_times.reserve(inputs.size());
        for (const ncnn::Mat& input : inputs) {
            const auto start = std::chrono::steady_clock::now();
            cached.push_back(infer(net, input, concatenated_output, concatenated_output_name));
            model_times.push_back(elapsed_ms(start));
        }
        if (!dump_packed_path.empty()) {
            std::ofstream dump(dump_packed_path, std::ios::binary);
            if (!dump) {
                throw std::runtime_error("failed to open packed dump: " + dump_packed_path);
            }
            for (const ncnn::Mat& level : cached.front().levels) {
                const size_t elements = level.total() * static_cast<size_t>(level.elempack);
                dump.write(
                    reinterpret_cast<const char*>(static_cast<const float*>(level)),
                    static_cast<std::streamsize>(elements * sizeof(float))
                );
            }
        }

        constexpr std::array<Stage, 5> stages{{Stage::D1, Stage::D2, Stage::D3, Stage::D4, Stage::D5}};
        std::array<StageSummary, 5> summaries;
        std::array<std::vector<std::vector<Detection>>, 5> kept_by_stage;
        for (size_t stage_index = 0; stage_index < stages.size(); ++stage_index) {
            const Stage stage = stages[stage_index];
            StageSummary& summary = summaries[stage_index];
            summary.stage = stage;
            std::vector<double> tail_times;
            double confidence_total = 0.0;
            double retained_total = 0.0;
            double dfl_total = 0.0;
            double kept_total = 0.0;
            kept_by_stage[stage_index].resize(cached.size());
            for (int repeat = 0; repeat < tail_repeats; ++repeat) {
                for (size_t sample = 0; sample < cached.size(); ++sample) {
                    const auto start = std::chrono::steady_clock::now();
                    DecodeResult decoded = decode_stage(cached[sample], stage, confidence, topk);
                    std::vector<Detection> kept = nms(
                        std::move(decoded.detections), nms_iou, max_keep, class_agnostic_nms
                    );
                    tail_times.push_back(elapsed_ms(start));
                    if (repeat == 0) {
                        kept_by_stage[stage_index][sample] = kept;
                        confidence_total += decoded.confidence_candidates;
                        retained_total += decoded.retained_candidates;
                        dfl_total += decoded.dfl_decodes;
                        kept_total += kept.size();
                    }
                }
            }
            summary.tail_only = summarize(tail_times);
            summary.mean_confidence_candidates = confidence_total / cached.size();
            summary.mean_retained_candidates = retained_total / cached.size();
            summary.mean_dfl_decodes = dfl_total / cached.size();
            summary.mean_kept = kept_total / cached.size();

            std::vector<double> combined_times;
            combined_times.reserve(inputs.size() * static_cast<size_t>(model_tail_repeats));
            for (int repeat = 0; repeat < model_tail_repeats; ++repeat) {
                for (const ncnn::Mat& input : inputs) {
                    const auto start = std::chrono::steady_clock::now();
                    SampleOutputs outputs = infer(net, input, concatenated_output, concatenated_output_name);
                    DecodeResult decoded = decode_stage(outputs, stage, confidence, topk);
                    (void)nms(std::move(decoded.detections), nms_iou, max_keep, class_agnostic_nms);
                    combined_times.push_back(elapsed_ms(start));
                }
            }
            summary.model_tail = summarize(combined_times);
        }

        summaries[0].correctness = compare_detections(kept_by_stage[0], kept_by_stage[0]);
        bool all_required_pass = true;
        for (size_t index = 1; index < summaries.size(); ++index) {
            summaries[index].correctness = compare_detections(kept_by_stage[0], kept_by_stage[index]);
            if (index <= 3 && !summaries[index].correctness.passed) {
                all_required_pass = false;
            }
        }
        const bool d5_pass = summaries[4].correctness.passed;
        // D5 remains a measured diagnostic only: its approximate exponential was
        // not retained by the preregistered route and may pass a workload-local
        // IoU gate without improving total latency across precision protocols.
        const char* selected = "HC-D4";

        std::ostringstream json;
        json << std::fixed << std::setprecision(6);
        json << "{\n"
             << "  \"schema_version\": 1,\n"
             << "  \"status\": \"" << (all_required_pass ? "PASS" : "FAIL") << "\",\n"
             << "  \"protocol\": {\"input_size\":640,\"threads\":" << threads
             << ",\"packing\":" << (packing ? "true" : "false") << ",\"warmup\":" << warmup
             << ",\"pool_allocator\":" << (pool_allocator ? "true" : "false")
             << ",\"input_tensors\":" << inputs.size() << ",\"tail_repeats\":" << tail_repeats
             << ",\"model_tail_repeats\":" << model_tail_repeats << ",\"confidence\":" << confidence
             << ",\"nms_iou\":" << nms_iou
             << ",\"nms_class_agnostic\":" << (class_agnostic_nms ? "true" : "false")
             << ",\"streaming_topk\":" << topk
             << ",\"max_keep\":" << max_keep << ",\"output_mode\":\"" << output_mode
             << "\",\"concatenated_output\":\"" << concatenated_output_name
             << "\",\"precision\":\"" << precision
             << "\",\"cpu_affinity_expected\":\"0-7\"},\n"
             << "  \"ncnn_options\": {\"use_fp16_packed\":" << (net.opt.use_fp16_packed ? "true" : "false")
             << ",\"use_fp16_storage\":" << (net.opt.use_fp16_storage ? "true" : "false")
             << ",\"use_fp16_arithmetic\":" << (net.opt.use_fp16_arithmetic ? "true" : "false")
             << ",\"use_bf16_storage\":" << (net.opt.use_bf16_storage ? "true" : "false")
             << "},\n"
             << "  \"contracts\": {\"regmaxes\":[12,12,16],\"residual_levels\":[true,true,false],"
             << "\"residual_alpha\":0.5,\"decoded_range\":15.0,"
             << "\"box_clipping\":\"after_nms_during_source_rescale\","
             << "\"output_names\":[\"out0\",\"out1\",\"out2\"]},\n"
             << "  \"model_only\": " << stats_json(summarize(model_times)) << ",\n"
             << "  \"gates\": {\"mean_iou_min\":0.99,\"class_mismatches_max\":0,\"missing_max\":0,\"extra_max\":0},\n"
             << "  \"selection_policy\": {\"retained_stage\":\"HC-D4\","
             << "\"reason\":\"exact DFL retained; approximate D5 is diagnostic only\","
             << "\"d5_correctness_gate_passed\":" << (d5_pass ? "true" : "false") << "},\n"
             << "  \"selected_stage\": \"" << selected << "\",\n"
             << "  \"stages\": {\n";
        for (size_t index = 0; index < summaries.size(); ++index) {
            const StageSummary& summary = summaries[index];
            json << "    \"" << stage_name(summary.stage) << "\": {\n"
                 << "      \"only_change\": \"" << stage_change(summary.stage) << "\",\n"
                 << "      \"tail_only\": " << stats_json(summary.tail_only) << ",\n"
                 << "      \"model_tail\": " << stats_json(summary.model_tail) << ",\n"
                 << "      \"mean_confidence_candidates\": " << summary.mean_confidence_candidates << ",\n"
                 << "      \"mean_retained_candidates\": " << summary.mean_retained_candidates << ",\n"
                 << "      \"mean_dfl_decodes\": " << summary.mean_dfl_decodes << ",\n"
                 << "      \"mean_kept\": " << summary.mean_kept << ",\n"
                 << "      \"correctness_vs_D1\": " << correctness_json(summary.correctness) << "\n"
                 << "    }" << (index + 1 == summaries.size() ? "\n" : ",\n");
        }
        json << "  }\n}\n";

        if (!output_path.empty()) {
            std::ofstream output(output_path);
            if (!output) {
                throw std::runtime_error("failed to open output report: " + output_path);
            }
            output << json.str();
        }
        std::cout << json.str();
        return all_required_pass ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "halo_tail_benchmark: " << error.what() << '\n';
        return 1;
    }
}
