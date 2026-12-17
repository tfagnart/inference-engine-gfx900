#include "cpu_matvec.hpp"
#include "gguf.hpp"
#include "hip_iq3_xxs.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_hip(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

auto device_buffer(std::size_t bytes) {
    void* buffer = nullptr;
    check_hip(hipMalloc(&buffer, bytes), "hipMalloc");
    return std::unique_ptr<void, decltype(&hipFree)>(buffer, hipFree);
}

void compare(const gfx900::GgufTensor& tensor, std::size_t expert) {
    const std::size_t width = tensor.shape[0];
    const std::size_t rows = tensor.shape[1];
    const auto weight_bytes = rows * ggml_row_size(GGML_TYPE_IQ3_XXS, width);
    const auto input_bytes = ggml_row_size(GGML_TYPE_Q8_K, width);
    const auto output_bytes = rows * sizeof(float);
    const auto weights = device_buffer(weight_bytes);
    const auto input = device_buffer(input_bytes);
    const auto output = device_buffer(output_bytes);
    auto* out = static_cast<float*>(output.get());
    check_hip(hipMemcpy(weights.get(), tensor.bytes.data() + expert * weight_bytes,
                        weight_bytes, hipMemcpyHostToDevice), "upload weights");

    if (gfx900::launch_iq3_xxs_matvec(weights.get(), input.get(), out, width - 1, rows)
        != hipErrorInvalidValue) {
        throw std::runtime_error("unaligned width accepted");
    }

    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::vector<std::byte> packed(input_bytes);
    std::vector<float> activation(width), expected(rows), actual(rows);
    double max = 0.0, sse = 0.0, warm_us = 0.0;
    for (int trial = 0; trial < 4; ++trial) {
        if (trial != 0) {
            for (std::size_t i = 0; i < width; ++i) {
                const int centered = static_cast<int>((i * (73 + 2 * trial) + 17 * trial) % 257) - 128;
                activation[i] = std::ldexp(centered / 113.0f, static_cast<int>(i / 256 % 3) - trial);
            }
        }
        gfx900::cpu_matvec(tensor, activation, expected, expert);
        quantize(activation.data(), packed.data(), width);
        check_hip(hipMemcpy(input.get(), packed.data(), input_bytes, hipMemcpyHostToDevice), "upload Q8_K");
        check_hip(gfx900::launch_iq3_xxs_matvec(weights.get(), input.get(), out, width, rows), "launch IQ3_XXS");
        check_hip(hipMemcpy(actual.data(), out, output_bytes, hipMemcpyDeviceToHost), "read IQ3_XXS");
        for (std::size_t i = 0; i < rows; ++i) {
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            const auto cpu_bits = std::bit_cast<std::uint32_t>(expected[i]);
            const auto gpu_bits = std::bit_cast<std::uint32_t>(actual[i]);
            if (!std::isfinite(error) || cpu_bits != gpu_bits) {
                throw std::runtime_error(tensor.name + " expert " + std::to_string(expert)
                    + " trial " + std::to_string(trial) + " row " + std::to_string(i)
                    + ": CPU bits=" + std::to_string(cpu_bits) + ", HIP bits=" + std::to_string(gpu_bits));
            }
            max = std::max(max, error);
            sse += error * error;
        }

        constexpr int repetitions = 20;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repetitions; ++i) {
            check_hip(gfx900::launch_iq3_xxs_matvec(weights.get(), input.get(), out, width, rows), "launch IQ3_XXS");
        }
        check_hip(hipDeviceSynchronize(), "synchronize IQ3_XXS");
        warm_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()
                   / repetitions;
    }
    std::cout << tensor.name << '\t' << expert << '\t' << width << '\t' << rows
              << '\t' << max << '\t' << std::sqrt(sse / (4 * rows)) << '\t' << warm_us / 4 << '\n';
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: hip-iq3-xxs FIRST_SHARD.gguf");
    hipDeviceProp_t device{};
    check_hip(hipGetDeviceProperties(&device, 0), "get HIP device properties");
    if (!std::string(device.gcnArchName).starts_with("gfx900")) {
        throw std::runtime_error("expected a gfx900 device");
    }
    check_hip(hipSetDevice(0), "select gfx900 device");
    const gfx900::GgufFile weights(argv[1]);
    std::cout << "tensor\texpert\twidth\trows\tmax\tRMS\twarm_us\n";
    for (const char* name : {"blk.8.ffn_down_exps.weight", "blk.13.ffn_gate_exps.weight",
                            "blk.13.ffn_up_exps.weight"}) {
        const auto& tensor = weights.tensor(name);
        if (tensor.type != GGML_TYPE_IQ3_XXS || tensor.shape.size() != 3 || tensor.shape[2] != 256) {
            throw std::runtime_error("unexpected IQ3_XXS expert tensor layout");
        }
        for (const std::size_t expert : {0, 7, 255}) compare(tensor, expert);
    }

    // Keep three GGUF blocks from each of 37 rows to exercise a partial wavefront.
    const auto& tensor = weights.tensor("blk.13.ffn_gate_exps.weight");
    constexpr std::size_t width = 3 * 256, rows = 37;
    const auto original_stride = ggml_row_size(GGML_TYPE_IQ3_XXS, tensor.shape[0]);
    const auto stride = ggml_row_size(GGML_TYPE_IQ3_XXS, width);
    std::vector<std::byte> packed(rows * stride);
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(tensor.bytes.data() + row * original_stride, stride, packed.data() + row * stride);
    }
    compare({tensor.name + ".slice", {width, rows, 1}, tensor.type, packed}, 0);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "hip-iq3-xxs: " << error.what() << '\n';
    return 1;
}
