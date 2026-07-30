#include "net.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static const char* value_after(int argc, char** argv, const char* key, const char* fallback)
{
    for (int i = 1; i + 1 < argc; ++i)
    {
        if (std::strcmp(argv[i], key) == 0)
            return argv[i + 1];
    }
    return fallback;
}

static int int_after(int argc, char** argv, const char* key, int fallback)
{
    return std::atoi(value_after(argc, argv, key, std::to_string(fallback).c_str()));
}

template<typename T>
static bool read_value(std::ifstream& stream, T& value)
{
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

static std::vector<ncnn::Mat> read_inputs(const char* path, int expected_size)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error(std::string("failed to open input tensor file: ") + path);
    uint32_t magic = 0;
    uint32_t count = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    if (!read_value(stream, magic) || !read_value(stream, count) || !read_value(stream, width)
        || !read_value(stream, height) || !read_value(stream, channels) || magic != 0x4E54454Eu)
        throw std::runtime_error("invalid input tensor file");
    if (width != static_cast<uint32_t>(expected_size) || height != static_cast<uint32_t>(expected_size)
        || channels != 3u)
        throw std::runtime_error("input tensor shape mismatch");
    const size_t value_count = static_cast<size_t>(width) * height * channels;
    std::vector<ncnn::Mat> inputs;
    inputs.reserve(count);
    for (uint32_t index = 0; index < count; ++index)
    {
        ncnn::Mat input(static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels));
        stream.read(reinterpret_cast<char*>(static_cast<float*>(input)),
                    static_cast<std::streamsize>(value_count * sizeof(float)));
        if (!stream)
            throw std::runtime_error("truncated input tensor file");
        inputs.push_back(input);
    }
    return inputs;
}

template<typename T>
static void write_binary(const T& value)
{
    std::cout.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

int main(int argc, char** argv)
{
    const char* param_path = value_after(argc, argv, "--param", "");
    const char* model_path = value_after(argc, argv, "--bin", "");
    const char* input_path = value_after(argc, argv, "--input-bin", "");
    const char* output_arg = value_after(argc, argv, "--output", "out0");
    const int input_size = int_after(argc, argv, "--input-size", 640);
    const int threads = int_after(argc, argv, "--threads", 8);
    const int packing = int_after(argc, argv, "--packing", 1);
    if (!*param_path || !*model_path || !*input_path)
    {
        std::cerr << "Usage: ncnn_batch_output_stream --param model.param --bin model.bin "
                     "--input-bin tensors.bin [--output out0 --input-size 640 --threads 8 --packing 1]\n";
        return 2;
    }

    std::vector<ncnn::Mat> inputs;
    try
    {
        inputs = read_inputs(input_path, input_size);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << "\n";
        return 3;
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = threads;
    net.opt.use_packing_layout = packing != 0;
    if (net.load_param(param_path) != 0 || net.load_model(model_path) != 0)
    {
        std::cerr << "failed to load model\n";
        return 4;
    }
    const std::vector<const char*>& input_names = net.input_names();
    if (input_names.empty())
        return 5;

    // Stream a self-describing deterministic sequence.  The caller hashes the
    // stream, so equality proves exact metadata and raw output-byte equality
    // for every fixed input without materializing two very large files.
    const uint32_t stream_magic = 0x48433234u; // HC24
    const uint32_t sample_count = static_cast<uint32_t>(inputs.size());
    write_binary(stream_magic);
    write_binary(sample_count);
    for (uint32_t index = 0; index < sample_count; ++index)
    {
        ncnn::Mat output;
        ncnn::Extractor extractor = net.create_extractor();
        extractor.input(input_names[0], inputs[index]);
        const int result = extractor.extract(output_arg, output);
        if (result != 0)
        {
            std::cerr << "extract failed at sample " << index << ": " << result << "\n";
            return 6;
        }
        const uint64_t byte_count = static_cast<uint64_t>(output.total()) * output.elemsize;
        write_binary(index);
        write_binary(output.dims);
        write_binary(output.w);
        write_binary(output.h);
        write_binary(output.d);
        write_binary(output.c);
        write_binary(output.elempack);
        write_binary(byte_count);
        std::cout.write(reinterpret_cast<const char*>(output.data), static_cast<std::streamsize>(byte_count));
        if (!std::cout)
            return 7;
    }
    return 0;
}
