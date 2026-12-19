#include "vision_encoder.hpp"

#include "hip_vision.hpp"
#include "vision_block.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// Portions derived from llama.cpp tools/mtmd (mtmd-graph.cpp build_norm /
// build_ffn, models/qwen3vl.cpp post-LayerNorm and multimodal projection) for
// the Qwen3-VL vision encoder and projector.
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// Source: https://github.com/ggml-org/llama.cpp/tree/ad4b0a3092d6ceec471ec6c973adbba817380351/tools/mtmd

namespace gfx900 {
namespace {

constexpr std::size_t embedding_width = 1152;
constexpr std::size_t text_width = 2048;
constexpr std::size_t merge_square = 4; // 2x2 patch groups
constexpr std::size_t block_count = 27;
constexpr float layer_norm_epsilon = 1e-6f;
constexpr std::size_t arena_slack = 1024 * 1024; // ggml graph and tensor descriptors

const GgufTensor& require_tensor(const GgufFile& gguf, std::string_view name) {
    try {
        return gguf.tensor(name);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument(std::string("missing tensor: ") + std::string(name));
    }
}

const GgufTensor& require_weight(const GgufFile& gguf, std::string_view name,
                                 std::initializer_list<std::uint64_t> shape,
                                 std::initializer_list<std::uint32_t> types) {
    const auto& tensor = require_tensor(gguf, name);
    if (std::ranges::find(types, tensor.type) == types.end() ||
        !std::ranges::equal(tensor.shape, shape)) {
        throw std::invalid_argument(std::string(name) + ": unexpected type or shape");
    }
    return tensor; // GgufFile has already validated the byte range for this type and shape.
}

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Gallocr = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

ggml_tensor* borrow(ggml_context* ctx, const GgufTensor& weights) {
    std::int64_t dimensions[GGML_MAX_DIMS] = {1, 1, 1, 1};
    std::ranges::copy(weights.shape, dimensions);
    auto* tensor = ggml_new_tensor(ctx, static_cast<ggml_type>(weights.type),
                                   static_cast<int>(weights.shape.size()), dimensions);
    ggml_set_name(tensor, weights.name.c_str());
    tensor->data = const_cast<std::byte*>(weights.bytes.data());
    return tensor;
}

// mtmd-graph.cpp build_norm() with NORM_TYPE_NORMAL: norm, weight, bias.
ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* cur, ggml_tensor* weight,
                        ggml_tensor* bias) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, layer_norm_epsilon), weight), bias);
}

void trace_floats(std::vector<float>& out, const ggml_tensor* tensor, std::size_t count) {
    out.resize(count);
    std::memcpy(out.data(), tensor->data, count * sizeof(float));
}

} // namespace

struct VisionEncoder::Impl {
    Context metadata{nullptr, ggml_free};
    std::unique_ptr<HipVision> hip;                  // null without use_hip; owns the vision VRAM
    std::vector<std::unique_ptr<VisionBlock>> blocks; // ascending layers 0..26
    ggml_tensor* post_ln_weight = nullptr;
    ggml_tensor* post_ln_bias = nullptr;
    ggml_tensor* mm0_weight = nullptr;
    ggml_tensor* mm0_bias = nullptr;
    ggml_tensor* mm2_weight = nullptr;
    ggml_tensor* mm2_bias = nullptr;
    const GgufTensor* mm0_source = nullptr;
    const GgufTensor* mm2_source = nullptr;
};

VisionEncoder::VisionEncoder(const GgufFile& gguf, bool use_hip) : impl_(std::make_unique<Impl>()) {
    // VisionBlock validates the tower metadata (architecture, projector type,
    // patch size, merge size, widths, block count, heads, layer-norm eps).
    if (gguf.metadata_unsigned("clip.vision.projection_dim") != text_width) {
        throw std::invalid_argument("expected a Qwen3-VL vision tower projecting to width 2048");
    }

    impl_->metadata.reset(ggml_init({12 * ggml_tensor_overhead(), nullptr, true}));
    auto* ctx = impl_->metadata.get();

    impl_->post_ln_weight = borrow(ctx, require_weight(gguf, "v.post_ln.weight",
                                                       {embedding_width}, {GGML_TYPE_F32}));
    impl_->post_ln_bias = borrow(ctx, require_weight(gguf, "v.post_ln.bias",
                                                     {embedding_width}, {GGML_TYPE_F32}));

    // mtmd-model.cpp PROJECTOR_TYPE_QWEN3VL: mm.0 is the up projection, mm.2
    // the down projection; both share one weight type.
    const auto& mm0_weight = require_weight(gguf, "mm.0.weight",
                                            {embedding_width * merge_square, embedding_width * merge_square},
                                            {GGML_TYPE_Q8_0, GGML_TYPE_BF16});
    impl_->mm0_weight = borrow(ctx, mm0_weight);
    impl_->mm0_bias = borrow(ctx, require_weight(gguf, "mm.0.bias",
                                                {embedding_width * merge_square}, {GGML_TYPE_F32}));
    const auto& mm2_weight = require_weight(gguf, "mm.2.weight",
                                            {embedding_width * merge_square, text_width}, {mm0_weight.type});
    impl_->mm2_weight = borrow(ctx, mm2_weight);
    impl_->mm2_bias = borrow(ctx, require_weight(gguf, "mm.2.bias", {text_width}, {GGML_TYPE_F32}));

    if (use_hip) impl_->hip = std::make_unique<HipVision>();
    if (impl_->hip) {
        // Upload the Q8_0 merger weights once; a BF16 projector uploads nothing.
        if (HipVision::supports(mm0_weight)) impl_->hip->register_weights(mm0_weight);
        if (HipVision::supports(mm2_weight)) impl_->hip->register_weights(mm2_weight);
    }
    impl_->mm0_source = &mm0_weight;
    impl_->mm2_source = &mm2_weight;

    impl_->blocks.reserve(block_count);
    for (std::size_t layer = 0; layer < block_count; ++layer) {
        impl_->blocks.push_back(std::make_unique<VisionBlock>(gguf, layer, impl_->hip.get()));
    }
}

VisionEncoder::~VisionEncoder() = default;

std::size_t VisionEncoder::hip_resident_bytes() const noexcept {
    return impl_->hip ? impl_->hip->resident_bytes() : 0;
}

std::size_t VisionEncoder::hip_resident_tensors() const noexcept {
    return impl_->hip ? impl_->hip->resident_tensors() : 0;
}

std::vector<float> VisionEncoder::encode(std::span<const float> positioned, std::size_t patches_x,
                                         std::size_t patches_y) const {
    // VisionBlock::forward validates the patch counts and the input size, and
    // frees its own graph, so only the running residual is kept between layers.
    std::vector<float> residual;
    std::span<const float> current = positioned;
    for (const auto& block : impl_->blocks) {
        residual = block->forward(current, patches_x, patches_y);
        current = std::span<const float>(residual.data(), residual.size());
    }
    return residual;
}

std::vector<float> VisionEncoder::project(std::span<const float> encoded,
                                          std::vector<float>* normalized) const {
    if (encoded.empty() || encoded.size() % (merge_square * embedding_width) != 0) {
        throw std::invalid_argument("encoded input must be non-empty and a multiple of 4 * 1152 floats");
    }
    const std::size_t patches = encoded.size() / embedding_width;
    const std::size_t groups = patches / merge_square;
    if (groups > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("patch grid too large for ggml");
    }

    const Context ctx(ggml_init({arena_slack, nullptr, true}), ggml_free);
    auto* graph = ggml_new_graph(ctx.get());

    auto* inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, embedding_width, patches);
    ggml_set_name(inp, "inp");
    ggml_set_input(inp);
    inp->data = const_cast<float*>(encoded.data());

    // models/qwen3vl.cpp: post-LayerNorm, then reshape 2x2 patch groups into
    // 4608 channels (a pure view of the contiguous patch-major layout).
    auto* normed = layer_norm(ctx.get(), inp, impl_->post_ln_weight, impl_->post_ln_bias);
    if (normalized) {
        ggml_set_output(normed);
    }
    auto* reshaped = ggml_reshape_2d(ctx.get(), normed, embedding_width * merge_square, groups);

    // mtmd-graph.cpp build_ffn() without gate: mm.0 + bias, GELU, mm.2 + bias.
    // Q8_0 weights go through the validated HIP kernel when a backend is given;
    // a BF16 projector keeps every projection on CPU.
    std::vector<std::unique_ptr<HipVisionNode>> nodes;
    const auto projection = [&](ggml_tensor* weight, const GgufTensor& source, ggml_tensor* input) {
        if (impl_->hip && HipVision::supports(source)) return impl_->hip->project(ctx.get(), source, input, nodes);
        return ggml_mul_mat(ctx.get(), weight, input);
    };
    auto* hidden = ggml_add(ctx.get(), projection(impl_->mm0_weight, *impl_->mm0_source, reshaped),
                            impl_->mm0_bias);
    auto* projected = ggml_add(ctx.get(), projection(impl_->mm2_weight, *impl_->mm2_source,
                                                    ggml_gelu(ctx.get(), hidden)), impl_->mm2_bias);
    ggml_build_forward_expand(graph, projected);

    const Gallocr gallocr(ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(gallocr.get(), graph)) {
        throw std::runtime_error("ggml vision projection allocation failed");
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const int threads = hw > 0 ? static_cast<int>(std::min<unsigned>(hw, 16)) : 1;
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    if (!nodes.empty()) {
        // A HIP failure inside a custom node is captured, not thrown through C;
        // the abort callback stops the remaining nodes of this graph.
        plan.abort_callback = &hip_vision_abort;
        plan.abort_callback_data = &nodes;
    }
    const auto status = ggml_graph_compute(graph, &plan);
    if (!nodes.empty()) impl_->hip->rethrow(nodes);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml vision projection compute failed");
    }

    if (normalized) {
        trace_floats(*normalized, normed, patches * embedding_width);
    }

    // The projection output is contiguous {2048, groups}, so the flat read is
    // group-major: group * 2048 + channel.
    std::vector<float> result(groups * text_width);
    std::memcpy(result.data(), projected->data, result.size() * sizeof(float));
    return result;
}

} // namespace gfx900
