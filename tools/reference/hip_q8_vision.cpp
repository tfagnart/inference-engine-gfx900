#include "gguf.hpp"
#include "hip_q8_vision.hpp"

#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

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

auto pinned_buffer(std::size_t bytes) {
    void* buffer = nullptr;
    check_hip(hipHostMalloc(&buffer, bytes), "hipHostMalloc");
    return std::unique_ptr<void, decltype(&hipHostFree)>(buffer, hipHostFree);
}

// Confirmed AVX2 order of the pinned ggml_vec_dot_q8_0_q8_0: 8 lanes of signed
// int32 quartet products, one fp32 FMA per block in order, hsum_float_8 fold.
float avx2_order(const block_q8_0* weight, const block_q8_0* input, std::size_t blocks) {
    float lanes[8]{};
    for (std::size_t b = 0; b < blocks; ++b) {
        const float scale = ggml_fp16_to_fp32(weight[b].d) * ggml_fp16_to_fp32(input[b].d);
        for (int lane = 0; lane < 8; ++lane) {
            int dot = 0;
            for (int j = 0; j < 4; ++j) {
                dot += weight[b].qs[4 * lane + j] * input[b].qs[4 * lane + j];
            }
            lanes[lane] = std::fma(scale, static_cast<float>(dot), lanes[lane]);
        }
    }
    const float p0 = lanes[0] + lanes[4], p1 = lanes[1] + lanes[5];
    const float p2 = lanes[2] + lanes[6], p3 = lanes[3] + lanes[7];
    return (p0 + p2) + (p1 + p3);
}

// Runs the CPU oracle and the GPU kernel on one weight matrix and returns the
// number of bit-exact values compared. Timings exclude all copies.
std::size_t compare(const std::string& name, std::uint32_t type, std::span<const std::byte> weight,
                    std::size_t width, std::size_t rows, std::size_t count) {
    if (type != GGML_TYPE_Q8_0 || width == 0 || width % QK8_0 != 0 || rows == 0 || count == 0) {
        throw std::runtime_error("expected a Q8_0 matrix: " + name);
    }
    const std::size_t blocks = width / QK8_0;
    const std::size_t weight_bytes = rows * blocks * sizeof(block_q8_0);
    const std::size_t input_bytes = count * blocks * sizeof(block_q8_0);
    const std::size_t output_bytes = count * rows * sizeof(float);
    if (weight.size() != weight_bytes) throw std::runtime_error("unexpected weight size: " + name);

    // Deterministic activations, same recipe as the CPU oracle.
    std::vector<float> activation(width * count);
    for (std::size_t i = 0; i < activation.size(); ++i) {
        const auto value = static_cast<int>((73 * i + 19 * (i / width)) % 257) - 128;
        activation[i] = std::ldexp(value / 113.0f, static_cast<int>((i / 32) % 5) - 2);
    }

    // GPU inputs: Q8_0 quantized on the pinned CPU type traits.
    const auto packed = pinned_buffer(input_bytes);
    auto* quantized = static_cast<block_q8_0*>(packed.get());
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (std::size_t col = 0; col < count; ++col) {
        quantize(activation.data() + col * width, quantized + col * blocks, width);
    }

    // CPU oracle: pinned ggml_mul_mat with a one-thread plan.
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({256 * 1024, nullptr, true}), ggml_free);
    auto* a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, width, rows);
    auto* b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, count);
    auto* out = ggml_mul_mat(ctx.get(), a, b);
    a->data = const_cast<std::byte*>(weight.data());
    b->data = activation.data();
    std::vector<float> expected(rows * count);
    out->data = expected.data();
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    auto plan = ggml_graph_plan(graph, 1, nullptr);
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    constexpr int cpu_repetitions = 5;
    double cpu_us = 0.0;
    for (int trial = 0; trial <= cpu_repetitions; ++trial) {
        const auto start = std::chrono::steady_clock::now();
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("CPU graph failed: " + name);
        }
        if (trial != 0) {
            cpu_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()
                      / cpu_repetitions;
        }
    }

    // The oracle must equal the confirmed AVX2 order bit for bit.
    const auto* weight_blocks = reinterpret_cast<const block_q8_0*>(weight.data());
    for (std::size_t col = 0; col < count; ++col) {
        for (std::size_t row = 0; row < rows; ++row) {
            const float dot = avx2_order(weight_blocks + row * blocks, quantized + col * blocks, blocks);
            if (std::bit_cast<std::uint32_t>(dot) != std::bit_cast<std::uint32_t>(expected[col * rows + row])) {
                throw std::runtime_error(name + " CPU mismatch at " + std::to_string(col) + ":" + std::to_string(row));
            }
        }
    }

    const auto weights = device_buffer(weight_bytes);
    const auto input = device_buffer(input_bytes);
    const auto output = device_buffer(output_bytes);
    auto* out_float = static_cast<float*>(output.get());
    check_hip(hipMemcpy(weights.get(), weight.data(), weight_bytes, hipMemcpyHostToDevice), "upload weights");
    check_hip(hipMemcpy(input.get(), packed.get(), input_bytes, hipMemcpyHostToDevice), "upload Q8_0");

    if (gfx900::launch_q8_vision_matmul(nullptr, input.get(), out_float, width, rows, count) != hipErrorInvalidValue ||
        gfx900::launch_q8_vision_matmul(weights.get(), input.get(), out_float, width, rows, 0) != hipErrorInvalidValue) {
        throw std::runtime_error("bad arguments accepted: " + name);
    }

    check_hip(gfx900::launch_q8_vision_matmul(weights.get(), input.get(), out_float, width, rows, count),
              "launch Q8_0 vision");

    // Resident timing after warmup, excluding copies.
    constexpr int warmup = 3, repetitions = 20;
    for (int i = 0; i < warmup; ++i) {
        check_hip(gfx900::launch_q8_vision_matmul(weights.get(), input.get(), out_float, width, rows, count),
                  "warmup launch");
    }
    check_hip(hipDeviceSynchronize(), "warmup synchronize");
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i) {
        check_hip(gfx900::launch_q8_vision_matmul(weights.get(), input.get(), out_float, width, rows, count),
                  "launch Q8_0 vision");
    }
    check_hip(hipDeviceSynchronize(), "synchronize");
    const double gpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()
                          / repetitions;

    std::vector<float> actual(output_bytes / sizeof(float));
    check_hip(hipMemcpy(actual.data(), output.get(), output_bytes, hipMemcpyDeviceToHost), "read output");

    double max = 0.0, sse = 0.0;
    std::size_t values = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        const auto cpu_bits = std::bit_cast<std::uint32_t>(expected[i]);
        const auto gpu_bits = std::bit_cast<std::uint32_t>(actual[i]);
        if (!std::isfinite(error) || cpu_bits != gpu_bits) {
            throw std::runtime_error(name + " GPU mismatch at " + std::to_string(values)
                + ": CPU bits=" + std::to_string(cpu_bits) + ", HIP bits=" + std::to_string(gpu_bits));
        }
        max = std::max(max, error);
        sse += error * error;
        ++values;
    }
    std::cout << name << '\t' << width << '\t' << rows << '\t' << count << '\t' << values
              << '\t' << max << '\t' << std::sqrt(sse / values) << '\t' << cpu_us << '\t' << gpu_us << '\n';
    return values;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: hip-q8-vision PROJECTOR-Q8_0.gguf");
    hipDeviceProp_t device{};
    check_hip(hipGetDeviceProperties(&device, 0), "get HIP device properties");
    if (!std::string(device.gcnArchName).starts_with("gfx900")) {
        throw std::runtime_error("expected a gfx900 device");
    }
    check_hip(hipSetDevice(0), "select gfx900 device");
    const gfx900::GgufFile projector(argv[1]);
    std::cout << "tensor\twidth\trows\tcount\tvalues\tmax\tRMS\tcpu_us\tgpu_us\n";
    std::size_t total = 0;
    for (const char* name : {"v.blk.0.attn_qkv.weight", "v.blk.0.attn_out.weight", "v.blk.0.ffn_up.weight",
                             "mm.0.weight", "mm.2.weight"}) {
        const auto& tensor = projector.tensor(name);
        if (tensor.type != GGML_TYPE_Q8_0 || tensor.shape.size() != 2 || tensor.shape[0] % QK8_0 != 0) {
            throw std::runtime_error("expected a Q8_0 matrix: " + tensor.name);
        }
        // 280 patches for the 448x160 OCR case on the tower, 70 merges for mm.
        const std::size_t large = std::string(name).starts_with("v.blk.") ? 280 : 70;
        for (const std::size_t count : {std::size_t(1), std::size_t(7), std::size_t(32), std::size_t(56), large}) {
            total += compare(tensor.name, tensor.type, tensor.bytes, tensor.shape[0], tensor.shape[1], count);
        }
    }

    // Partial wavefront: keep 37 rows of the first tower matrix.
    const auto& tensor = projector.tensor("v.blk.0.attn_qkv.weight");
    constexpr std::size_t rows = 37;
    const auto stride = ggml_row_size(GGML_TYPE_Q8_0, tensor.shape[0]);
    std::vector<std::byte> sliced(rows * stride);
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(tensor.bytes.data() + row * stride, stride, sliced.data() + row * stride);
    }
    total += compare(tensor.name + ".slice37", tensor.type, sliced, tensor.shape[0], rows, 32);

    std::cout << "TOTAL\t" << total << " exact values\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "hip-q8-vision: " << error.what() << '\n';
    return 1;
}
