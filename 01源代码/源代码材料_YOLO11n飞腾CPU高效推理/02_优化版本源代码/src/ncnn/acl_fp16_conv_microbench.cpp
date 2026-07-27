#include "arm_compute/core/TensorInfo.h"
#include "arm_compute/core/TensorShape.h"
#include "arm_compute/core/Types.h"
#include "arm_compute/runtime/NEON/functions/NEConvolutionLayer.h"
#include "arm_compute/runtime/Scheduler.h"
#include "arm_compute/runtime/Tensor.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ConvCase {
    const char* name;
    const char* reference_branch_shape;
    int w;
    int h;
    int ifm;
    int ofm;
    int kernel;
    int stride;
    int pad;
};

struct BenchRow {
    std::string name;
    std::string reference_branch_shape;
    std::string method;
    int w = 0;
    int h = 0;
    int ifm = 0;
    int ofm = 0;
    int kernel = 0;
    int stride = 0;
    int pad = 0;
    bool fast_math = false;
    int warmup = 0;
    int runs = 0;
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double gflops = 0.0;
    uint64_t checksum = 0;
};

double now_ms()
{
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

int env_int(const char* name, int fallback)
{
    const char* value = std::getenv(name);
    if (!value || !value[0])
        return fallback;
    return std::max(1, std::atoi(value));
}

std::string method_name(arm_compute::ConvolutionMethod method)
{
    switch (method)
    {
    case arm_compute::ConvolutionMethod::GEMM:
        return "GEMM";
    case arm_compute::ConvolutionMethod::GEMM_CONV2D:
        return "GEMM_CONV2D";
    case arm_compute::ConvolutionMethod::DIRECT:
        return "DIRECT";
    case arm_compute::ConvolutionMethod::WINOGRAD:
        return "WINOGRAD";
    case arm_compute::ConvolutionMethod::FFT:
        return "FFT";
    default:
        return "UNKNOWN";
    }
}

int output_size(int in, int kernel, int stride, int pad)
{
    return (in + 2 * pad - kernel) / stride + 1;
}

void fill_f16_tensor(arm_compute::Tensor& tensor, uint32_t seed)
{
    const size_t bytes = tensor.info()->total_size();
    auto* data = reinterpret_cast<__fp16*>(tensor.buffer());
    const size_t n = bytes / sizeof(__fp16);
    uint32_t state = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i)
    {
        state = state * 1664525u + 1013904223u;
        const int bucket = static_cast<int>((state >> 24) & 31u) - 16;
        data[i] = static_cast<__fp16>(static_cast<float>(bucket) * 0.015625f);
    }
}

uint64_t checksum_tensor(const arm_compute::Tensor& tensor)
{
    const uint8_t* data = tensor.buffer();
    const size_t bytes = tensor.info()->total_size();
    uint64_t acc = 1469598103934665603ull;
    const size_t step = std::max<size_t>(1, bytes / 4096);
    for (size_t i = 0; i < bytes; i += step)
    {
        acc ^= static_cast<uint64_t>(data[i]);
        acc *= 1099511628211ull;
    }
    return acc;
}

BenchRow run_case(const ConvCase& cc, bool fast_math, int warmup, int runs)
{
    using namespace arm_compute;

    const int out_w = output_size(cc.w, cc.kernel, cc.stride, cc.pad);
    const int out_h = output_size(cc.h, cc.kernel, cc.stride, cc.pad);
    if (out_w <= 0 || out_h <= 0)
        throw std::runtime_error("invalid output shape for " + std::string(cc.name));

    Tensor input;
    Tensor weights;
    Tensor bias;
    Tensor output;

    TensorInfo input_info(TensorShape(cc.w, cc.h, cc.ifm), 1, DataType::F16);
    TensorInfo weights_info(TensorShape(cc.kernel, cc.kernel, cc.ifm, cc.ofm), 1, DataType::F16);
    TensorInfo bias_info(TensorShape(cc.ofm), 1, DataType::F16);
    TensorInfo output_info(TensorShape(out_w, out_h, cc.ofm), 1, DataType::F16);

    input_info.set_data_layout(DataLayout::NCHW);
    weights_info.set_data_layout(DataLayout::NCHW);
    bias_info.set_data_layout(DataLayout::NCHW);
    output_info.set_data_layout(DataLayout::NCHW);

    const PadStrideInfo conv_info(cc.stride, cc.stride, cc.pad, cc.pad);
    const Size2D dilation(1U, 1U);
    const ActivationLayerInfo act_info;

    const Status status = NEConvolutionLayer::validate(&input_info, &weights_info, &bias_info, &output_info, conv_info, WeightsInfo(), dilation, act_info, fast_math);
    if (!bool(status))
        throw std::runtime_error("ACL validate failed for " + std::string(cc.name) + ": " + status.error_description());

    const ConvolutionMethod method = NEConvolutionLayer::get_convolution_method(&input_info, &weights_info, &output_info, conv_info, WeightsInfo(), dilation, act_info, fast_math);

    input.allocator()->init(input_info);
    weights.allocator()->init(weights_info);
    bias.allocator()->init(bias_info);
    output.allocator()->init(output_info);

    NEConvolutionLayer conv;
    conv.configure(&input, &weights, &bias, &output, conv_info, WeightsInfo(), dilation, act_info, fast_math);

    input.allocator()->allocate();
    weights.allocator()->allocate();
    bias.allocator()->allocate();
    output.allocator()->allocate();

    fill_f16_tensor(input, 20260617u);
    fill_f16_tensor(weights, 20260618u);
    fill_f16_tensor(bias, 20260619u);

    conv.prepare();
    for (int i = 0; i < warmup; ++i)
        conv.run();

    std::vector<double> times;
    times.reserve(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i)
    {
        const double t0 = now_ms();
        conv.run();
        const double t1 = now_ms();
        times.push_back(t1 - t0);
    }
    std::sort(times.begin(), times.end());
    double sum = 0.0;
    for (double v : times)
        sum += v;

    const double ops = 2.0 * static_cast<double>(out_w) * static_cast<double>(out_h) *
                       static_cast<double>(cc.ofm) * static_cast<double>(cc.ifm) *
                       static_cast<double>(cc.kernel) * static_cast<double>(cc.kernel);

    BenchRow row;
    row.name = cc.name;
    row.reference_branch_shape = cc.reference_branch_shape;
    row.method = method_name(method);
    row.w = cc.w;
    row.h = cc.h;
    row.ifm = cc.ifm;
    row.ofm = cc.ofm;
    row.kernel = cc.kernel;
    row.stride = cc.stride;
    row.pad = cc.pad;
    row.fast_math = fast_math;
    row.warmup = warmup;
    row.runs = runs;
    row.mean_ms = sum / std::max(1, runs);
    row.p50_ms = times[static_cast<size_t>(runs / 2)];
    row.p95_ms = times[std::min(static_cast<size_t>(runs - 1), static_cast<size_t>(runs * 95 / 100))];
    row.min_ms = times.front();
    row.max_ms = times.back();
    row.gflops = (ops / 1.0e9) / (row.mean_ms / 1000.0);
    row.checksum = checksum_tensor(output);
    return row;
}

void print_json(const std::vector<BenchRow>& rows, int threads)
{
    std::cout << "{\n";
    std::cout << "  \"backend\": \"ACL_NEConvolutionLayer_F16\",\n";
    std::cout << "  \"threads\": " << threads << ",\n";
    std::cout << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i)
    {
        const BenchRow& r = rows[i];
        std::cout << "    {"
                  << "\"name\":\"" << r.name << "\","
                  << "\"reference_branch_shape\":\"" << r.reference_branch_shape << "\","
                  << "\"method\":\"" << r.method << "\","
                  << "\"w\":" << r.w << ","
                  << "\"h\":" << r.h << ","
                  << "\"ifm\":" << r.ifm << ","
                  << "\"ofm\":" << r.ofm << ","
                  << "\"kernel\":" << r.kernel << ","
                  << "\"stride\":" << r.stride << ","
                  << "\"pad\":" << r.pad << ","
                  << "\"fast_math\":" << (r.fast_math ? "true" : "false") << ","
                  << "\"warmup\":" << r.warmup << ","
                  << "\"runs\":" << r.runs << ","
                  << "\"mean_ms\":" << r.mean_ms << ","
                  << "\"p50_ms\":" << r.p50_ms << ","
                  << "\"p95_ms\":" << r.p95_ms << ","
                  << "\"min_ms\":" << r.min_ms << ","
                  << "\"max_ms\":" << r.max_ms << ","
                  << "\"gflops\":" << r.gflops << ","
                  << "\"checksum\":" << r.checksum
                  << "}";
        if (i + 1 != rows.size())
            std::cout << ",";
        std::cout << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
}

} // namespace

int main()
{
    const int threads = env_int("ACL_CONV_THREADS", env_int("OMP_NUM_THREADS", 8));
    const int warmup = env_int("ACL_CONV_WARMUP", 5);
    const int runs = env_int("ACL_CONV_RUNS", 30);

    arm_compute::Scheduler::get().set_num_threads(threads);

    const std::vector<ConvCase> cases = {
        {"sgemm_80x80_c256_to256_1x1", "fp16sa_sgemm:80x80x32", 80, 80, 256, 256, 1, 1, 0},
        {"sgemm_82x82_c128_to128_1x1", "fp16sa_sgemm:82x82x16", 82, 82, 128, 128, 1, 1, 0},
        {"sgemm_160x160_c48_to64_1x1", "fp16sa_sgemm:160x160x6", 160, 160, 48, 64, 1, 1, 0},
        {"sgemm_80x80_c64_to64_1x1", "fp16sa_sgemm:80x80x8", 80, 80, 64, 64, 1, 1, 0},
        {"sgemm_40x40_c192_to256_1x1", "fp16sa_sgemm:40x40x24", 40, 40, 192, 256, 1, 1, 0},
        {"sgemm_80x80_c80_to80_1x1", "fp16sa_sgemm:80x80x10", 80, 80, 80, 80, 1, 1, 0},
        {"winograd_82x82_c64_to64_3x3", "fp16sa_winograd63:82x82x8", 82, 82, 64, 64, 3, 1, 1},
        {"direct_322x322_c16_to32_3x3s2", "fp16sa_direct_3x3s2_pack8:322x322x2", 322, 322, 16, 32, 3, 2, 1},
        {"direct_162x162_c64_to128_3x3s2", "fp16sa_direct_3x3s2_pack8:162x162x8", 162, 162, 64, 128, 3, 2, 1},
        {"first_642x642_c3_to16_3x3s2", "fp16sa_direct_3x3s2_pack1to8:642x642x3", 642, 642, 3, 16, 3, 2, 1},
    };

    std::vector<BenchRow> rows;
    try
    {
        for (const ConvCase& cc : cases)
        {
            rows.push_back(run_case(cc, false, warmup, runs));
            rows.push_back(run_case(cc, true, warmup, runs));
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "acl_fp16_conv_microbench_error: " << e.what() << "\n";
        return 2;
    }

    print_json(rows, threads);
    return 0;
}

