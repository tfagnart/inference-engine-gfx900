#include "hip_vision.hpp"

#ifdef GFX900_HIP

#include "hip_q8_vision.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gfx900 {
namespace {

// QK8_0, the block width the validated kernel is built around.
constexpr std::size_t q8_0_block = 32;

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

} // namespace

struct HipVision::Impl {
    std::map<const GgufTensor*, DeviceBuffer> weights;
    std::vector<std::byte> quantized; // shared host Q8_0 scratch, grown to the largest projection
    DeviceBuffer activation{nullptr, hipFree};
    DeviceBuffer output{nullptr, hipFree};
    std::size_t activation_bytes = 0;
    std::size_t output_bytes = 0;
    std::size_t resident_bytes = 0;
};

HipVision::HipVision() : impl_(std::make_unique<Impl>()) {
    if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma()) {
        throw std::runtime_error("--hip requires the pinned ggml CPU build with AVX2 and FMA");
    }
    int count = 0;
    check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (count == 0) {
        throw std::runtime_error("no HIP device for the vision path");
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

HipVision::~HipVision() = default;

bool HipVision::supports(const GgufTensor& tensor) noexcept {
    return tensor.type == GGML_TYPE_Q8_0 && tensor.shape.size() == 2 && tensor.shape[0] > 0 &&
           tensor.shape[0] <= std::numeric_limits<int>::max() &&
           tensor.shape[0] % q8_0_block == 0 && tensor.shape[1] > 0 &&
           tensor.shape[1] <= std::numeric_limits<std::int32_t>::max();
}

void HipVision::register_weights(const GgufTensor& tensor) {
    if (!supports(tensor)) {
        throw std::runtime_error("register_weights expects a Q8_0 vision tensor: " + tensor.name);
    }
    if (impl_->weights.contains(&tensor)) return;
    const auto width = static_cast<std::size_t>(tensor.shape[0]);
    const auto rows = static_cast<std::size_t>(tensor.shape[1]);
    const auto row_bytes = ggml_row_size(GGML_TYPE_Q8_0, static_cast<int>(width));
    if (rows > tensor.bytes.size() / row_bytes || rows * row_bytes != tensor.bytes.size()) {
        throw std::runtime_error("unexpected Q8_0 vision tensor size: " + tensor.name);
    }
    DeviceBuffer buffer = allocate(tensor.bytes.size());
    check(hipMemcpy(buffer.get(), tensor.bytes.data(), tensor.bytes.size(), hipMemcpyHostToDevice),
          "upload " + tensor.name);
    impl_->weights.emplace(&tensor, std::move(buffer));
    impl_->resident_bytes += tensor.bytes.size();
}

ggml_tensor* HipVision::project(ggml_context* ctx, const GgufTensor& weight, ggml_tensor* input,
                                std::vector<std::unique_ptr<HipVisionNode>>& nodes) {
    if (!supports(weight) || input == nullptr || input->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(input) || input->ne[0] != static_cast<int64_t>(weight.shape[0]) ||
        input->ne[2] != 1 || input->ne[3] != 1) {
        throw std::runtime_error("invalid HIP vision projection shapes: " + weight.name);
    }
    const auto found = impl_->weights.find(&weight);
    if (found == impl_->weights.end()) {
        throw std::runtime_error("unregistered vision weight: " + weight.name);
    }
    nodes.push_back(std::make_unique<HipVisionNode>(
        HipVisionNode{this, found->second.get(), weight.shape[0], weight.shape[1], {}}));
    ggml_tensor* args[] = {input};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, static_cast<int64_t>(weight.shape[1]), input->ne[1], 1, 1,
                          args, 1, &hip_vision_compute, 1, nodes.back().get());
}

void HipVision::rethrow(const std::vector<std::unique_ptr<HipVisionNode>>& nodes) const {
    for (const auto& node : nodes) {
        if (node->error) std::rethrow_exception(node->error);
    }
}

std::size_t HipVision::resident_bytes() const noexcept {
    return impl_->resident_bytes;
}

std::size_t HipVision::resident_tensors() const noexcept {
    return impl_->weights.size();
}

void HipVision::run(ggml_tensor* dst, HipVisionNode* node) {
    constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();
    const auto* input = dst->src[0];
    const std::size_t count = dst->ne[1] > 0 ? static_cast<std::size_t>(dst->ne[1]) : 0;
    if (input == nullptr || input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
        input->ne[0] != static_cast<int64_t>(node->width) || dst->type != GGML_TYPE_F32 ||
        dst->ne[0] != static_cast<int64_t>(node->rows) || count == 0 || dst->data == nullptr ||
        input->data == nullptr ||
        count > max / node->rows / sizeof(float) || count > max / node->width) {
        throw std::runtime_error("invalid HIP vision projection shapes");
    }

    // Shared scratch, grown to the largest projection of the image and reused.
    const std::size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, static_cast<int>(node->width));
    const std::size_t activation_bytes = count * row_bytes;
    const std::size_t output_bytes = count * node->rows * sizeof(float);
    if (impl_->quantized.size() < activation_bytes) impl_->quantized.resize(activation_bytes);
    if (impl_->activation_bytes < activation_bytes) {
        impl_->activation = allocate(activation_bytes);
        impl_->activation_bytes = activation_bytes;
    }
    if (impl_->output_bytes < output_bytes) {
        impl_->output = allocate(output_bytes);
        impl_->output_bytes = output_bytes;
    }

    // One Q8_0 row per activation column, with the pinned CPU type traits.
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    if (!quantize) {
        throw std::runtime_error("missing CPU Q8_0 quantizer");
    }
    const auto* source = static_cast<const float*>(input->data);
    if (!std::all_of(source, source + count * node->width, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("non-finite HIP vision projection input");
    }
    for (std::size_t col = 0; col < count; ++col) {
        quantize(source + col * node->width, impl_->quantized.data() + col * row_bytes,
                 static_cast<int64_t>(node->width));
    }

    check(hipMemcpy(impl_->activation.get(), impl_->quantized.data(), activation_bytes,
                    hipMemcpyHostToDevice),
          "upload Q8_0 vision");
    check(launch_q8_vision_matmul(node->weights, impl_->activation.get(),
                                  static_cast<float*>(impl_->output.get()), node->width, node->rows, count),
          "launch Q8_0 vision");
    check(hipMemcpy(dst->data, impl_->output.get(), output_bytes, hipMemcpyDeviceToHost),
          "read Q8_0 vision");
}

} // namespace gfx900

void gfx900::hip_vision_compute(ggml_tensor* dst, int, int, void* userdata) {
    auto* node = static_cast<HipVisionNode*>(userdata);
    try {
        node->backend->run(dst, node);
    } catch (...) {
        node->error = std::current_exception();
    }
}

bool gfx900::hip_vision_abort(void* data) {
    const auto* nodes = static_cast<const std::vector<std::unique_ptr<HipVisionNode>>*>(data);
    for (const auto& node : *nodes) {
        if (node->error) return true;
    }
    return false;
}

#else

#include <stdexcept>

namespace gfx900 {

// CPU-only build: the API stays, but asking for the GPU path fails loudly at run
// time instead of silently computing on the CPU or breaking the link.
struct HipVision::Impl {};

HipVision::HipVision() {
    throw std::runtime_error("this build has no HIP runtime; rebuild with GFX900_ROCM_SDK for --hip");
}

HipVision::~HipVision() = default;

bool HipVision::supports(const GgufTensor&) noexcept {
    return false;
}

void HipVision::register_weights(const GgufTensor&) {
    throw std::runtime_error("this build has no HIP runtime");
}

ggml_tensor* HipVision::project(ggml_context*, const GgufTensor&, ggml_tensor*,
                                std::vector<std::unique_ptr<HipVisionNode>>&) {
    throw std::runtime_error("this build has no HIP runtime");
}

void HipVision::rethrow(const std::vector<std::unique_ptr<HipVisionNode>>&) const {
    throw std::runtime_error("this build has no HIP runtime");
}

std::size_t HipVision::resident_bytes() const noexcept {
    return 0;
}

std::size_t HipVision::resident_tensors() const noexcept {
    return 0;
}

} // namespace gfx900

bool gfx900::hip_vision_abort(void*) {
    return false;
}

#endif
