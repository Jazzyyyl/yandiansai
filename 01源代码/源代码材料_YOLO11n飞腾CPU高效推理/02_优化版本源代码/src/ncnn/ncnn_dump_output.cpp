#include "net.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static const char* value_after(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

static int int_after(int argc, char** argv, const char* key, int fallback) {
    return std::atoi(value_after(argc, argv, key, std::to_string(fallback).c_str()));
}

static float float_after(int argc, char** argv, const char* key, float fallback) {
    return std::strtof(value_after(argc, argv, key, std::to_string(fallback).c_str()), nullptr);
}

template <typename T>
static bool read_value(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(f);
}

static ncnn::Mat read_input_tensor(const char* path, int expected_size, int sample_index, uint32_t& sample_count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("failed to open input tensor file: ") + path);
    }
    uint32_t magic = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t c = 0;
    if (!read_value(f, magic) || !read_value(f, sample_count) || !read_value(f, w) || !read_value(f, h) ||
        !read_value(f, c) || magic != 0x4E54454Eu) {
        throw std::runtime_error("invalid input tensor file");
    }
    if (w != static_cast<uint32_t>(expected_size) || h != static_cast<uint32_t>(expected_size) || c != 3u) {
        throw std::runtime_error("input tensor shape mismatch");
    }
    if (sample_index < 0 || static_cast<uint32_t>(sample_index) >= sample_count) {
        throw std::runtime_error("sample index out of range");
    }
    const size_t values = static_cast<size_t>(w) * h * c;
    const std::streamoff offset = static_cast<std::streamoff>(5 * sizeof(uint32_t)) +
                                  static_cast<std::streamoff>(sample_index) *
                                      static_cast<std::streamoff>(values * sizeof(float));
    f.seekg(offset, std::ios::beg);
    ncnn::Mat input(static_cast<int>(w), static_cast<int>(h), static_cast<int>(c));
    f.read(reinterpret_cast<char*>(static_cast<float*>(input)),
           static_cast<std::streamsize>(values * sizeof(float)));
    if (!f) {
        throw std::runtime_error("truncated input tensor file");
    }
    return input;
}

int main(int argc, char** argv) {
    const char* param_path = value_after(argc, argv, "--param", "");
    const char* bin_path = value_after(argc, argv, "--bin", "");
    const char* out_bin = value_after(argc, argv, "--out-bin", "");
    const char* out_json = value_after(argc, argv, "--out-json", "");
    const char* output_name_arg = value_after(argc, argv, "--output", "");
    const std::string precision = value_after(argc, argv, "--precision", "default");
    const char* input_bin = value_after(argc, argv, "--input-bin", "");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int sample_index = int_after(argc, argv, "--sample-index", 0);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int packing = int_after(argc, argv, "--packing", 0);
    const float fill = float_after(argc, argv, "--fill", 0.01f);

    if (std::strlen(param_path) == 0 || std::strlen(bin_path) == 0 || std::strlen(out_bin) == 0 ||
        std::strlen(out_json) == 0) {
        std::cerr << "Usage: ncnn_dump_output --param model.param --bin model.bin "
                  << "--out-bin output.bin --out-json output.json "
                  << "[--output out0 --input-size 640 --threads 8 --packing 0|1 "
                  << "--precision default|fp32 --input-bin tensors.bin --sample-index 0 "
                  << "--fill 0.01]\n";
        return 2;
    }
    if (precision != "default" && precision != "fp32") {
        std::cerr << "--precision must be default or fp32\n";
        return 2;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    if (precision == "fp32") {
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_bf16_storage = false;
    }

    if (net.load_param(param_path) != 0) {
        std::cerr << "failed to load param: " << param_path << "\n";
        return 3;
    }
    if (net.load_model(bin_path) != 0) {
        std::cerr << "failed to load bin: " << bin_path << "\n";
        return 4;
    }

    const std::vector<const char*>& input_names = net.input_names();
    const std::vector<const char*>& output_names = net.output_names();
    if (input_names.empty() || output_names.empty()) {
        std::cerr << "model has empty input/output names\n";
        return 5;
    }
    const char* output_name = std::strlen(output_name_arg) > 0 ? output_name_arg : output_names[0];

    ncnn::Mat input;
    uint32_t input_sample_count = 1;
    if (std::strlen(input_bin) > 0) {
        try {
            input = read_input_tensor(input_bin, input_size, sample_index, input_sample_count);
        } catch (const std::exception& exc) {
            std::cerr << exc.what() << "\n";
            return 9;
        }
    } else {
        input = ncnn::Mat(input_size, input_size, 3);
        input.fill(fill);
    }

    ncnn::Mat output;
    ncnn::Extractor ex = net.create_extractor();
    ex.input(input_names[0], input);
    const int ret = ex.extract(output_name, output);
    if (ret != 0) {
        std::cerr << "extract failed: " << ret << "\n";
        return 6;
    }

    const int storage_elembits = output.elembits();
    if (storage_elembits == 16) {
        ncnn::Mat output_fp32;
        if (net.opt.use_bf16_storage && !net.opt.use_fp16_storage) {
            ncnn::cast_bfloat16_to_float32(output, output_fp32, net.opt);
        } else {
            ncnn::cast_float16_to_float32(output, output_fp32, net.opt);
        }
        if (output_fp32.empty() || output_fp32.elembits() != 32) {
            std::cerr << "failed to convert 16-bit output storage to float32\n";
            return 10;
        }
        output = output_fp32;
    } else if (storage_elembits != 32) {
        std::cerr << "unsupported output storage bits: " << storage_elembits << "\n";
        return 10;
    }

    const size_t count = output.total() * static_cast<size_t>(output.elempack);
    const float* values = output;
    std::ofstream bout(out_bin, std::ios::binary);
    if (!bout) {
        std::cerr << "failed to open output bin: " << out_bin << "\n";
        return 7;
    }
    bout.write(reinterpret_cast<const char*>(values), static_cast<std::streamsize>(count * sizeof(float)));
    bout.close();

    std::ofstream jout(out_json);
    if (!jout) {
        std::cerr << "failed to open output json: " << out_json << "\n";
        return 8;
    }
    jout << "{\n"
         << "  \"param\": \"" << param_path << "\",\n"
         << "  \"bin\": \"" << bin_path << "\",\n"
         << "  \"input\": \"" << input_names[0] << "\",\n"
         << "  \"output\": \"" << output_name << "\",\n"
         << "  \"input_size\": " << input_size << ",\n"
         << "  \"input_bin\": \"" << input_bin << "\",\n"
         << "  \"input_sample_count\": " << input_sample_count << ",\n"
         << "  \"sample_index\": " << sample_index << ",\n"
         << "  \"threads\": " << threads << ",\n"
         << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
         << "  \"precision\": \"" << precision << "\",\n"
         << "  \"ncnn_options\": {"
         << "\"use_fp16_packed\": " << (net.opt.use_fp16_packed ? "true" : "false") << ", "
         << "\"use_fp16_storage\": " << (net.opt.use_fp16_storage ? "true" : "false") << ", "
         << "\"use_fp16_arithmetic\": " << (net.opt.use_fp16_arithmetic ? "true" : "false") << ", "
         << "\"use_bf16_storage\": " << (net.opt.use_bf16_storage ? "true" : "false") << "},\n"
         << "  \"fill\": " << fill << ",\n"
         << "  \"count\": " << count << ",\n"
         << "  \"storage_elembits\": " << storage_elembits << ",\n"
         << "  \"export_elembits\": " << output.elembits() << ",\n"
         << "  \"elempack\": " << output.elempack << ",\n"
         << "  \"shape\": [" << output.w << ", " << output.h << ", " << output.c << ", " << output.dims << "]\n"
         << "}\n";
    return 0;
}
