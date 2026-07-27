#include "net.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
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

int main(int argc, char** argv) {
    const char* param_path = value_after(argc, argv, "--param", "");
    const char* bin_path = value_after(argc, argv, "--bin", "");
    const char* out_bin = value_after(argc, argv, "--out-bin", "");
    const char* out_json = value_after(argc, argv, "--out-json", "");
    const char* output_name_arg = value_after(argc, argv, "--output", "");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int packing = int_after(argc, argv, "--packing", 0);
    const float fill = float_after(argc, argv, "--fill", 0.01f);

    if (std::strlen(param_path) == 0 || std::strlen(bin_path) == 0 || std::strlen(out_bin) == 0 ||
        std::strlen(out_json) == 0) {
        std::cerr << "Usage: ncnn_dump_output --param model.param --bin model.bin "
                  << "--out-bin output.bin --out-json output.json "
                  << "[--output out0 --input-size 640 --threads 8 --packing 0|1 --fill 0.01]\n";
        return 2;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;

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

    ncnn::Mat input(input_size, input_size, 3);
    input.fill(fill);

    ncnn::Mat output;
    ncnn::Extractor ex = net.create_extractor();
    ex.input(input_names[0], input);
    const int ret = ex.extract(output_name, output);
    if (ret != 0) {
        std::cerr << "extract failed: " << ret << "\n";
        return 6;
    }

    const size_t count = output.total();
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
         << "  \"threads\": " << threads << ",\n"
         << "  \"packing\": " << (packing != 0 ? "true" : "false") << ",\n"
         << "  \"fill\": " << fill << ",\n"
         << "  \"count\": " << count << ",\n"
         << "  \"shape\": [" << output.w << ", " << output.h << ", " << output.c << ", " << output.dims << "]\n"
         << "}\n";
    return 0;
}

