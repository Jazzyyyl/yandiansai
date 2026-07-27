#pragma once

#include "mat.h"

#include <string>
#include <vector>

namespace phytium {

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

enum class OutputProfile {
    Out0Baseline,
    Tail301Fast,
    PerLevelTailFast,
};

enum class DflLayout {
    CoordBin,
    BinCoord,
};

struct DflDecodeConfig {
    DflLayout layout = DflLayout::CoordBin;
    int regmax = 0;
    float rp_range = 0.0f;
    std::vector<float> centers;
};

OutputProfile parse_output_profile(const std::string& value);
const char* output_profile_name(OutputProfile profile);
const char* output_blob_for_profile(OutputProfile profile, const char* fallback);

DflLayout parse_dfl_layout(const std::string& value);
const char* dfl_layout_name(DflLayout layout);
DflDecodeConfig make_dfl_decode_config(DflLayout layout, int regmax, float rp_range, const std::string& centers);
DflDecodeConfig resolve_dfl_decode_config(const DflDecodeConfig& config, int tail_features);
std::string dfl_centers_json(const DflDecodeConfig& config);

std::vector<Detection> decode_out0(const ncnn::Mat& out, const TensorMeta& meta, float conf_thr);
std::vector<Detection> decode_tail301(
    const ncnn::Mat& tail,
    const TensorMeta& meta,
    int input_size,
    const DflDecodeConfig& config,
    float conf_thr
);
std::vector<Detection> decode_tail301(
    const ncnn::Mat& tail,
    const TensorMeta& meta,
    int input_size,
    DflLayout layout,
    float conf_thr
);
std::vector<Detection> decode_perlevel_tail(
    const std::vector<ncnn::Mat>& box_tails,
    const std::vector<ncnn::Mat>& cls_logits,
    const TensorMeta& meta,
    const std::vector<int>& strides,
    const DflDecodeConfig& config,
    float conf_thr
);
std::vector<Detection> decode_perlevel_tail(
    const std::vector<ncnn::Mat>& box_tails,
    const std::vector<ncnn::Mat>& cls_logits,
    const TensorMeta& meta,
    const std::vector<int>& strides,
    const std::vector<DflDecodeConfig>& configs,
    float conf_thr
);

std::vector<int> nms_indices(const std::vector<Detection>& detections, float iou_thr, int max_keep);
std::vector<Detection> nms_detections(const std::vector<Detection>& detections, float iou_thr, int max_keep);
float box_iou(const Detection& a, const Detection& b);

} // namespace phytium

