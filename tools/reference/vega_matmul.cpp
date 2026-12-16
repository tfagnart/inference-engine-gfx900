#include "gguf.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GFX900_HIP
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

struct Result {
    std::vector<float> output;
    double cold_us, warm_us;
};

Result compute(ggml_backend_t backend, const gfx900::GgufTensor& weights, std::span<const float> input, int rows) {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({256 * 1024, nullptr, true}), ggml_free);
    auto* a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, weights.shape[0], rows);
    auto* b = ggml_new_tensor_2d(ctx.get(), static_cast<ggml_type>(weights.type), weights.shape[0], weights.shape[1]);
    auto* output = ggml_mul_mat(ctx.get(), b, a);
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    const auto device = ggml_backend_get_device(backend);
    if (!ggml_backend_dev_supports_op(device, output)) {
        throw std::runtime_error(std::string(ggml_backend_name(backend)) + " does not support " + weights.name);
    }
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("cannot allocate matrix test tensors");
    ggml_backend_tensor_set(a, input.data(), 0, input.size_bytes());
    ggml_backend_tensor_set(b, weights.bytes.data(), 0, ggml_nbytes(b));

    const auto execute = [&] {
        const auto start = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("device graph failed");
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    };
    const auto cold = execute();
    double warm = 0.0;
    constexpr int repetitions = 10;
    for (int i = 0; i < repetitions; ++i) warm += execute();
    Result result{std::vector<float>(ggml_nelements(output)), cold, warm / repetitions};
    ggml_backend_tensor_get(output, result.output.data(), 0, ggml_nbytes(output));
    return result;
}

void check(ggml_backend_t cpu, ggml_backend_t gpu, const gfx900::GgufTensor& weights, int rows) {
    std::vector<float> input(weights.shape[0] * rows);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i * 73 % 257) - 128) / 113.0f;
    }
    const auto expected = compute(cpu, weights, input, rows);
    const auto actual = compute(gpu, weights, input, rows);
    double max = 0.0, sse = 0.0, norm = 0.0;
    std::size_t above_tolerance = 0;
    for (std::size_t i = 0; i < actual.output.size(); ++i) {
        const double a = actual.output[i], b = expected.output[i];
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("non-finite device matmul");
        const auto error = std::abs(a - b);
        max = std::max(max, error);
        above_tolerance += error > 5e-6 + 2e-6 * std::abs(b);
        sse += error * error;
        norm += b * b;
    }
    std::cout << weights.name << '\t' << ggml_type_name(static_cast<ggml_type>(weights.type))
              << '\t' << rows << '\t' << max << '\t' << std::sqrt(sse / actual.output.size())
              << '\t' << std::sqrt(sse / norm) << '\t' << above_tolerance
              << '\t' << actual.output.size() << '\t' << expected.warm_us
              << '\t' << actual.cold_us << '\t' << actual.warm_us << '\n';
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("usage: device-matmul FIRST_SHARD.gguf PROJECTOR.gguf");
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
        ggml_backend_cpu_init(), ggml_backend_free);
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(
#ifdef GFX900_HIP
        ggml_backend_cuda_init(0), ggml_backend_free);
#else
        ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), ggml_backend_free);
#endif
    if (!cpu || !gpu) throw std::runtime_error("CPU and discrete GPU backends are required");
    std::cout << "CPU\t" << ggml_backend_name(cpu.get()) << "\nGPU\t" << ggml_backend_name(gpu.get()) << '\n';
    std::cout << "tensor\ttype\tbatch\tmax\tRMS\trelative_RMS\tabove_tolerance\tvalues"
                 "\tcpu_warm_us\tgpu_first_us\tgpu_warm_us\n";
    ggml_backend_cpu_set_n_threads(cpu.get(), 6);
    const gfx900::GgufFile weights(argv[1]);
    for (const char* name : {"blk.0.ffn_gate_inp.weight", "blk.0.ffn_down_shexp.weight",
                            "blk.0.ssm_beta_alpha.weight", "blk.0.attn_qkv_gate.weight",
                            "blk.1.ssm_out.weight", "blk.0.ssm_out.weight",
                            "blk.0.ffn_gate_exps.weight", "blk.2.ffn_down_exps.weight",
                            "blk.8.ffn_down_exps.weight", "blk.0.ffn_down_exps.weight",
                            "blk.3.ffn_down_exps.weight", "blk.1.attn_qkv_gate.weight",
                            "blk.1.ffn_gate_exps.weight"}) {
        const auto& tensor = weights.tensor(name);
        for (const int rows : {1, 16}) check(cpu.get(), gpu.get(), tensor, rows);
    }
    const gfx900::GgufFile projector(argv[2]);
    for (const char* name : {"v.blk.0.attn_qkv.weight", "v.blk.0.ffn_down.weight", "mm.2.weight"}) {
        check(cpu.get(), gpu.get(), projector.tensor(name), 56);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
