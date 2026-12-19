#include "hip_experts.hpp"

#ifdef GFX900_HIP

#include "hip_iq3_xxs.hpp"
#include "hip_q6_head.hpp"
#include "logit_head.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gfx900 {
namespace {

// QK_K, the block width the validated kernel is built around.
constexpr std::size_t qk_k = 256;

using DeviceBuffer = std::unique_ptr<void, decltype(&hipFree)>;

void check(hipError_t status, const std::string& operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(operation + ": " + hipGetErrorString(status));
    }
}

DeviceBuffer allocate(std::size_t bytes) {
    void* buffer = nullptr;
    check(hipMalloc(&buffer, bytes), "hipMalloc");
    return {buffer, hipFree};
}

// Validates the routed expert list (1..8, each < max_expert) and packs the ids as uint32 so
// the grouped kernel receives them by value with no extra host-to-device copy.
std::array<std::uint32_t, 8> pack_ids(std::span<const std::size_t> experts, std::size_t max_expert,
                                      const std::string& name) {
    if (experts.empty() || experts.size() > 8) {
        throw std::runtime_error("HIP grouped projection needs 1..8 experts: " + name);
    }
    std::array<std::uint32_t, 8> ids{};
    for (std::size_t k = 0; k < experts.size(); ++k) {
        if (experts[k] >= max_expert || experts[k] > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("expert id out of range: " + name);
        }
        ids[k] = static_cast<std::uint32_t>(experts[k]);
    }
    return ids;
}

} // namespace

struct HipExperts::Impl {
    // Grows the host quantize buffer and the device activation scratch to at least bytes.
    void ensure_activation(std::size_t bytes) {
        if (quantized.size() < bytes) {
            quantized.resize(bytes);
        }
        if (activation_bytes < bytes) {
            activation = allocate(bytes);
            activation_bytes = bytes;
        }
    }
    // Grows the device output scratch to at least bytes.
    void ensure_output(std::size_t bytes) {
        if (output_bytes < bytes) {
            output = allocate(bytes);
            output_bytes = bytes;
        }
    }

    void upload(const GgufTensor& tensor, std::size_t needed_activation, std::size_t needed_output) {
        ensure_activation(needed_activation);
        ensure_output(needed_output);
        const auto bytes = tensor.bytes.size();
        DeviceBuffer buffer = allocate(bytes);
        check(hipMemcpy(buffer.get(), tensor.bytes.data(), bytes, hipMemcpyHostToDevice), "upload " + tensor.name);
        weights.emplace(&tensor, std::move(buffer));
        resident_bytes += bytes;
    }

    std::map<const GgufTensor*, DeviceBuffer> weights;
    DeviceBuffer activation{nullptr, hipFree};
    DeviceBuffer output{nullptr, hipFree};
    std::size_t activation_bytes = 0;
    std::size_t output_bytes = 0;
    std::vector<std::byte> quantized;
    std::size_t resident_bytes = 0;
};

HipExperts::HipExperts() : impl_(std::make_unique<Impl>()) {
    if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma()) {
        throw std::runtime_error("--hip requires the pinned ggml CPU build with AVX2 and FMA");
    }
    int count = 0;
    check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (count == 0) {
        throw std::runtime_error("no HIP device for the expert path");
    }
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, 0), "hipGetDeviceProperties");
    const std::string arch(props.gcnArchName);
    if (arch.substr(0, arch.find(':')) != "gfx900") {
        throw std::runtime_error("expected a gfx900 device, found " + arch);
    }
    check(hipSetDevice(0), "hipSetDevice");
    // The pinned CPU quantizer and row sizes below need the CPU backend initialized.
    ggml_cpu_init();
}

HipExperts::~HipExperts() = default;

bool HipExperts::supports(const GgufTensor& tensor) noexcept {
    return tensor.type == GGML_TYPE_IQ3_XXS && tensor.shape.size() == 3 && tensor.shape[0] > 0 &&
           tensor.shape[0] <= std::numeric_limits<int>::max() && tensor.shape[0] % qk_k == 0;
}

void HipExperts::register_weights(const GgufTensor& tensor) {
    if (!supports(tensor)) {
        throw std::runtime_error("register_weights expects an IQ3_XXS expert tensor: " + tensor.name);
    }
    if (impl_->weights.contains(&tensor)) return;
    const auto width = static_cast<int>(tensor.shape[0]);
    const std::size_t rows = tensor.shape[1], experts = tensor.shape[2];
    const std::size_t row_bytes = ggml_row_size(GGML_TYPE_IQ3_XXS, width);
    const std::size_t bytes = tensor.bytes.size();
    if (rows == 0 || experts == 0 || rows > bytes / row_bytes / experts ||
        rows * row_bytes * experts != bytes) {
        throw std::runtime_error("unexpected IQ3_XXS expert tensor size: " + tensor.name);
    }
    impl_->upload(tensor, ggml_row_size(GGML_TYPE_Q8_K, width), rows * sizeof(float));
}

void HipExperts::matvec(const GgufTensor& tensor, std::span<const float> input, std::span<float> output,
                        std::size_t expert) {
    const auto& shape = tensor.shape;
    if (!supports(tensor) || input.size() != shape[0] || output.size() != shape[1] || expert >= shape[2]) {
        throw std::runtime_error("invalid HIP matrix-vector dimensions: " + tensor.name);
    }
    if (!std::ranges::all_of(input, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("non-finite HIP matrix-vector input: " + tensor.name);
    }
    const auto found = impl_->weights.find(&tensor);
    if (found == impl_->weights.end()) {
        throw std::runtime_error("unregistered expert tensor: " + tensor.name);
    }

    const std::size_t width = input.size();
    const std::size_t rows = output.size();
    const std::size_t weight_bytes = rows * ggml_row_size(GGML_TYPE_IQ3_XXS, static_cast<int>(width));
    const std::size_t activation_bytes = ggml_row_size(GGML_TYPE_Q8_K, static_cast<int>(width));
    const void* weights = static_cast<const std::byte*>(found->second.get()) + expert * weight_bytes;

    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    if (!quantize) {
        throw std::runtime_error("missing CPU Q8_K quantizer: " + tensor.name);
    }
    quantize(input.data(), impl_->quantized.data(), static_cast<int>(width));

    check(hipMemcpy(impl_->activation.get(), impl_->quantized.data(), activation_bytes, hipMemcpyHostToDevice),
          "upload Q8_K");
    check(launch_iq3_xxs_matvec(weights, impl_->activation.get(),
                               static_cast<float*>(impl_->output.get()), width, rows),
          "launch IQ3_XXS");
    check(hipMemcpy(output.data(), impl_->output.get(), rows * sizeof(float), hipMemcpyDeviceToHost),
          "read IQ3_XXS");
}

void HipExperts::matvec_shared(const GgufTensor& tensor, std::span<const float> input,
                               std::span<float> outputs, std::span<const std::size_t> experts) {
    const auto& shape = tensor.shape;
    const std::size_t count = experts.size();
    if (!supports(tensor) || count == 0 || count > 8 || input.size() != shape[0] ||
        outputs.size() != count * shape[1]) {
        throw std::runtime_error("invalid HIP shared matrix-vector dimensions: " + tensor.name);
    }
    const auto ids = pack_ids(experts, static_cast<std::size_t>(shape[2]), tensor.name);
    if (!std::ranges::all_of(input, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("non-finite HIP shared matrix-vector input: " + tensor.name);
    }
    const auto found = impl_->weights.find(&tensor);
    if (found == impl_->weights.end()) {
        throw std::runtime_error("unregistered expert tensor: " + tensor.name);
    }

    const std::size_t width = shape[0];
    const std::size_t rows = shape[1];
    const std::size_t activation_bytes = ggml_row_size(GGML_TYPE_Q8_K, static_cast<int>(width));
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    if (!quantize) {
        throw std::runtime_error("missing CPU Q8_K quantizer: " + tensor.name);
    }

    impl_->ensure_activation(activation_bytes);
    impl_->ensure_output(count * rows * sizeof(float));
    quantize(input.data(), impl_->quantized.data(), static_cast<int>(width));

    check(hipMemcpy(impl_->activation.get(), impl_->quantized.data(), activation_bytes, hipMemcpyHostToDevice),
          "upload Q8_K");
    check(launch_iq3_xxs_matvec_batch(found->second.get(), ids.data(), count, impl_->activation.get(),
                                      false, static_cast<float*>(impl_->output.get()), width, rows),
          "launch IQ3_XXS shared");
    check(hipMemcpy(outputs.data(), impl_->output.get(), count * rows * sizeof(float), hipMemcpyDeviceToHost),
          "read IQ3_XXS shared");
}

void HipExperts::matvec_batch(const GgufTensor& tensor, std::span<const float> inputs,
                              std::span<float> outputs, std::span<const std::size_t> experts) {
    const auto& shape = tensor.shape;
    const std::size_t count = experts.size();
    if (!supports(tensor) || count == 0 || count > 8 || inputs.size() != count * shape[0] ||
        outputs.size() != count * shape[1]) {
        throw std::runtime_error("invalid HIP batch matrix-vector dimensions: " + tensor.name);
    }
    const auto ids = pack_ids(experts, static_cast<std::size_t>(shape[2]), tensor.name);
    if (!std::ranges::all_of(inputs, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("non-finite HIP batch matrix-vector input: " + tensor.name);
    }
    const auto found = impl_->weights.find(&tensor);
    if (found == impl_->weights.end()) {
        throw std::runtime_error("unregistered expert tensor: " + tensor.name);
    }

    const std::size_t width = shape[0];
    const std::size_t rows = shape[1];
    const std::size_t activation_bytes = ggml_row_size(GGML_TYPE_Q8_K, static_cast<int>(width));
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    if (!quantize) {
        throw std::runtime_error("missing CPU Q8_K quantizer: " + tensor.name);
    }

    impl_->ensure_activation(count * activation_bytes);
    impl_->ensure_output(count * rows * sizeof(float));
    // Quantize in expert order so slice e lands at activation + e * activation_bytes.
    for (std::size_t k = 0; k < count; ++k) {
        quantize(inputs.data() + k * width, impl_->quantized.data() + k * activation_bytes,
                 static_cast<int>(width));
    }

    check(hipMemcpy(impl_->activation.get(), impl_->quantized.data(), count * activation_bytes,
                    hipMemcpyHostToDevice),
          "upload Q8_K batch");
    check(launch_iq3_xxs_matvec_batch(found->second.get(), ids.data(), count, impl_->activation.get(),
                                      true, static_cast<float*>(impl_->output.get()), width, rows),
          "launch IQ3_XXS batch");
    check(hipMemcpy(outputs.data(), impl_->output.get(), count * rows * sizeof(float), hipMemcpyDeviceToHost),
          "read IQ3_XXS batch");
}

void HipExperts::register_head(const GgufTensor& tensor) {
    if (tensor.type != GGML_TYPE_Q6_K || tensor.shape.size() != 2 || tensor.shape[0] != model_width ||
        tensor.shape[1] != vocab) {
        throw std::runtime_error("register_head expects the Q6_K output projection: " + tensor.name);
    }
    if (impl_->weights.contains(&tensor)) return;
    const std::size_t row_bytes = ggml_row_size(GGML_TYPE_Q6_K, static_cast<int>(model_width));
    if (tensor.bytes.size() != vocab * row_bytes) {
        throw std::runtime_error("unexpected output projection size: " + tensor.name);
    }
    impl_->upload(tensor, ggml_row_size(GGML_TYPE_Q8_K, static_cast<int>(model_width)), vocab * sizeof(float));
}

void HipExperts::project_head(const GgufTensor& tensor, std::span<const float> input,
                             std::span<float> output) {
    if (tensor.type != GGML_TYPE_Q6_K || tensor.shape.size() != 2 || tensor.shape[0] != model_width ||
        tensor.shape[1] != vocab || input.size() != model_width || output.size() != vocab) {
        throw std::runtime_error("invalid HIP head dimensions: " + tensor.name);
    }
    if (!std::ranges::all_of(input, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("non-finite HIP head input: " + tensor.name);
    }
    const auto found = impl_->weights.find(&tensor);
    if (found == impl_->weights.end()) {
        throw std::runtime_error("unregistered head tensor: " + tensor.name);
    }

    const std::size_t activation_bytes = ggml_row_size(GGML_TYPE_Q8_K, static_cast<int>(model_width));
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    if (!quantize) {
        throw std::runtime_error("missing CPU Q8_K quantizer: " + tensor.name);
    }
    quantize(input.data(), impl_->quantized.data(), static_cast<int>(model_width));

    check(hipMemcpy(impl_->activation.get(), impl_->quantized.data(), activation_bytes, hipMemcpyHostToDevice),
          "upload head Q8_K");
    check(launch_q6_head_matvec(found->second.get(), impl_->activation.get(),
                                static_cast<float*>(impl_->output.get()), vocab),
          "launch Q6_K head");
    check(hipMemcpy(output.data(), impl_->output.get(), vocab * sizeof(float), hipMemcpyDeviceToHost),
          "read Q6_K head");
}

std::size_t HipExperts::resident_bytes() const noexcept {
    return impl_->resident_bytes;
}

std::size_t HipExperts::resident_tensors() const noexcept {
    return impl_->weights.size();
}

} // namespace gfx900

#else

#include <stdexcept>

namespace gfx900 {

// CPU-only build: the API stays, but asking for the GPU path fails loudly at run
// time instead of silently computing on the CPU or breaking the link.
struct HipExperts::Impl {};

HipExperts::HipExperts() {
    throw std::runtime_error("this build has no HIP runtime; rebuild with GFX900_ROCM_SDK for --hip");
}

HipExperts::~HipExperts() = default;

bool HipExperts::supports(const GgufTensor&) noexcept {
    return false;
}

void HipExperts::register_weights(const GgufTensor&) {
    throw std::runtime_error("this build has no HIP runtime");
}

void HipExperts::matvec(const GgufTensor&, std::span<const float>, std::span<float>, std::size_t) {
    throw std::runtime_error("this build has no HIP runtime");
}

void HipExperts::matvec_shared(const GgufTensor&, std::span<const float>, std::span<float>,
                               std::span<const std::size_t>) {
    throw std::runtime_error("this build has no HIP runtime");
}

void HipExperts::matvec_batch(const GgufTensor&, std::span<const float>, std::span<float>,
                              std::span<const std::size_t>) {
    throw std::runtime_error("this build has no HIP runtime");
}

void HipExperts::register_head(const GgufTensor&) {
    throw std::runtime_error("this build has no HIP runtime");
}

void HipExperts::project_head(const GgufTensor&, std::span<const float>, std::span<float>) {
    throw std::runtime_error("this build has no HIP runtime");
}

std::size_t HipExperts::resident_bytes() const noexcept {
    return 0;
}

std::size_t HipExperts::resident_tensors() const noexcept {
    return 0;
}

} // namespace gfx900

#endif
