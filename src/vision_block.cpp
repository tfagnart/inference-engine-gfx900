#include "vision_block.hpp"

#include "hip_vision.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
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
// build_attn / build_ffn, models/qwen3vl.cpp layer graph and position ids,
// mtmd-subcontext.cpp QWEN3VL position planes) for the Qwen3-VL vision block.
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
constexpr std::size_t head_count = 16;
constexpr std::size_t head_width = 72;
constexpr std::size_t qkv_width = embedding_width * 3;
constexpr std::size_t ffn_width = 4304;
constexpr std::size_t patch_size = 16;
constexpr std::size_t merge_size = 2;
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

struct VisionBlock::Impl {
    Context metadata{nullptr, ggml_free};
    HipVision* hip = nullptr; // null keeps every projection on the CPU graph
    const GgufTensor* qkv_source = nullptr;
    const GgufTensor* out_source = nullptr;
    const GgufTensor* up_source = nullptr;
    ggml_tensor* ln1_weight = nullptr;
    ggml_tensor* ln1_bias = nullptr;
    ggml_tensor* ln2_weight = nullptr;
    ggml_tensor* ln2_bias = nullptr;
    ggml_tensor* qkv_weight = nullptr;
    ggml_tensor* qkv_bias = nullptr;
    ggml_tensor* out_weight = nullptr;
    ggml_tensor* out_bias = nullptr;
    ggml_tensor* up_weight = nullptr;
    ggml_tensor* up_bias = nullptr;
    ggml_tensor* down_weight = nullptr;
    ggml_tensor* down_bias = nullptr;
};

VisionBlock::VisionBlock(const GgufFile& gguf, std::size_t layer, HipVision* hip)
    : impl_(std::make_unique<Impl>()) {
    impl_->hip = hip;
    if (gguf.metadata_string("general.architecture") != "clip" ||
        gguf.metadata_string("clip.projector_type") != "qwen3vl_merger" ||
        gguf.metadata_unsigned("clip.vision.patch_size") != patch_size ||
        gguf.metadata_unsigned("clip.vision.spatial_merge_size") != merge_size) {
        throw std::invalid_argument("expected a Qwen3-VL projector with 16x16 patches and 2x2 merge");
    }
    const auto explicit_head_width = gguf.metadata_unsigned("clip.vision.attention.head_dim").value_or(0);
    if (gguf.metadata_unsigned("clip.vision.embedding_length") != embedding_width ||
        gguf.metadata_unsigned("clip.vision.feed_forward_length") != ffn_width ||
        gguf.metadata_unsigned("clip.vision.block_count") != block_count ||
        gguf.metadata_unsigned("clip.vision.attention.head_count") != head_count ||
        (explicit_head_width != 0 && explicit_head_width != head_width) ||
        gguf.metadata_float32("clip.vision.attention.layer_norm_epsilon") != layer_norm_epsilon) {
        throw std::invalid_argument("expected a Qwen3-VL vision tower with 27 blocks of width 1152 and 16 heads of width 72");
    }
    if (layer >= block_count) {
        throw std::invalid_argument("layer index is out of range");
    }

    impl_->metadata.reset(ggml_init({12 * ggml_tensor_overhead(), nullptr, true}));
    auto* ctx = impl_->metadata.get();
    const std::string prefix = "v.blk." + std::to_string(layer) + ".";

    const auto& qkv_weight = require_weight(gguf, prefix + "attn_qkv.weight",
                                            {embedding_width, qkv_width},
                                            {GGML_TYPE_Q8_0, GGML_TYPE_BF16});
    // mtmd loads ffn_down as F16 next to Q8_0 weights and as BF16 next to BF16 weights.
    const std::uint32_t down_type = qkv_weight.type == GGML_TYPE_Q8_0 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    const auto& out_weight = require_weight(gguf, prefix + "attn_out.weight",
                                            {embedding_width, embedding_width}, {qkv_weight.type});
    const auto& up_weight = require_weight(gguf, prefix + "ffn_up.weight",
                                            {embedding_width, ffn_width}, {qkv_weight.type});
    const auto& down_weight = require_weight(gguf, prefix + "ffn_down.weight",
                                            {ffn_width, embedding_width}, {down_type});

    impl_->ln1_weight = borrow(ctx, require_weight(gguf, prefix + "ln1.weight", {embedding_width}, {GGML_TYPE_F32}));
    impl_->ln1_bias = borrow(ctx, require_weight(gguf, prefix + "ln1.bias", {embedding_width}, {GGML_TYPE_F32}));
    impl_->ln2_weight = borrow(ctx, require_weight(gguf, prefix + "ln2.weight", {embedding_width}, {GGML_TYPE_F32}));
    impl_->ln2_bias = borrow(ctx, require_weight(gguf, prefix + "ln2.bias", {embedding_width}, {GGML_TYPE_F32}));
    impl_->qkv_weight = borrow(ctx, qkv_weight);
    impl_->qkv_bias = borrow(ctx, require_weight(gguf, prefix + "attn_qkv.bias", {qkv_width}, {GGML_TYPE_F32}));
    impl_->out_weight = borrow(ctx, out_weight);
    impl_->out_bias = borrow(ctx, require_weight(gguf, prefix + "attn_out.bias", {embedding_width}, {GGML_TYPE_F32}));
    impl_->up_weight = borrow(ctx, up_weight);
    impl_->up_bias = borrow(ctx, require_weight(gguf, prefix + "ffn_up.bias", {ffn_width}, {GGML_TYPE_F32}));
    impl_->down_weight = borrow(ctx, down_weight);
    impl_->down_bias = borrow(ctx, require_weight(gguf, prefix + "ffn_down.bias", {embedding_width}, {GGML_TYPE_F32}));
    impl_->qkv_source = &qkv_weight;
    impl_->out_source = &out_weight;
    impl_->up_source = &up_weight;
    if (hip) {
        // Only Q8_0 projections are uploaded once; BF16 weights and the F16 down
        // projection stay on the CPU graph without any vision VRAM allocation.
        for (const auto* source : {impl_->qkv_source, impl_->out_source, impl_->up_source}) {
            if (HipVision::supports(*source)) hip->register_weights(*source);
        }
    }
}

VisionBlock::~VisionBlock() = default;

std::vector<float> VisionBlock::forward(std::span<const float> input, std::size_t patches_x,
                                        std::size_t patches_y, VisionBlockTrace* trace) const {
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    if (patches_x == 0 || patches_y == 0 || patches_x % merge_size != 0 || patches_y % merge_size != 0) {
        throw std::invalid_argument("patch counts must be non-zero and even");
    }
    if (patches_x > max / patches_y) {
        throw std::invalid_argument("patch counts overflow");
    }
    const std::size_t patches = patches_x * patches_y;
    if (patches > max / embedding_width || patches > std::numeric_limits<std::int32_t>::max() ||
        patches > max / sizeof(float) / head_count / patches) {
        throw std::invalid_argument("patch grid too large for ggml");
    }
    if (input.size() != patches * embedding_width) {
        throw std::invalid_argument("input size does not match patch counts");
    }

    // Positions follow the same TL, TR, BL, BR order as each 2x2 patch group.
    std::vector<std::int32_t> positions(4 * patches);
    constexpr auto patches_per_group = merge_size * merge_size;
    const auto groups_per_row = patches_x / merge_size;
    for (std::size_t i = 0; i < patches; ++i) {
        const auto group = i / patches_per_group;
        const auto local = i % patches_per_group;
        const auto y = static_cast<std::int32_t>(group / groups_per_row * merge_size + local / merge_size);
        const auto x = static_cast<std::int32_t>(group % groups_per_row * merge_size + local % merge_size);
        positions[i] = y;
        positions[patches + i] = x;
        positions[2 * patches + i] = y;
        positions[3 * patches + i] = x;
    }

    // Intermediates come from the CPU graph allocator; the context only holds
    // the graph and the tensor descriptors.
    const Context ctx(ggml_init({arena_slack, nullptr, true}), ggml_free);
    auto* graph = ggml_new_graph(ctx.get());

    // Q8_0 weights go through the validated HIP kernel when a backend is given;
    // every other weight type (and a BF16 projector) keeps the CPU
    // ggml_mul_mat. The node states live until after ggml_graph_compute and
    // feed the abort callback.
    std::vector<std::unique_ptr<HipVisionNode>> nodes;
    const auto projection = [&](ggml_tensor* weight, const GgufTensor& source, ggml_tensor* input) {
        if (impl_->hip && HipVision::supports(source)) return impl_->hip->project(ctx.get(), source, input, nodes);
        return ggml_mul_mat(ctx.get(), weight, input);
    };

    auto* positions_tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * patches);
    ggml_set_name(positions_tensor, "positions");
    ggml_set_input(positions_tensor);
    positions_tensor->data = positions.data();

    auto* inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, embedding_width, patches);
    ggml_set_name(inp, "inp");
    ggml_set_input(inp);
    inp->data = const_cast<float*>(input.data());

    auto* ln1 = layer_norm(ctx.get(), inp, impl_->ln1_weight, impl_->ln1_bias);
    if (trace) {
        ggml_set_output(ln1);
    }

    // models/qwen3vl.cpp: fused qkv projection, then bias. The mul_mat result is
    // always F32, so the q/k/v views use F32 row sizes.
    auto* qkv = ggml_add(ctx.get(), projection(impl_->qkv_weight, *impl_->qkv_source, ln1), impl_->qkv_bias);
    auto* q = ggml_view_3d(ctx.get(), qkv, head_width, head_count, patches,
                           ggml_row_size(GGML_TYPE_F32, head_width), qkv->nb[1], 0);
    auto* k = ggml_view_3d(ctx.get(), qkv, head_width, head_count, patches,
                           ggml_row_size(GGML_TYPE_F32, head_width), qkv->nb[1],
                           ggml_row_size(GGML_TYPE_F32, embedding_width));
    auto* v = ggml_view_3d(ctx.get(), qkv, head_width, head_count, patches,
                           ggml_row_size(GGML_TYPE_F32, head_width), qkv->nb[1],
                           ggml_row_size(GGML_TYPE_F32, 2 * embedding_width));

    // mtmd-graph.cpp: 2D M-RoPE for vision, sections head_width / 4 each.
    int sections[4] = {static_cast<int>(head_width / 4), static_cast<int>(head_width / 4),
                       static_cast<int>(head_width / 4), static_cast<int>(head_width / 4)};
    auto* q_rope = ggml_rope_multi(ctx.get(), q, positions_tensor, nullptr, head_width / 2, sections,
                                   GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    auto* k_rope = ggml_rope_multi(ctx.get(), k, positions_tensor, nullptr, head_width / 2, sections,
                                   GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    if (trace) {
        ggml_set_output(q_rope);
        ggml_set_output(k_rope);
    }

    // mtmd-graph.cpp build_attn() flash-disabled path: bidirectional, no mask.
    auto* qp = ggml_permute(ctx.get(), q_rope, 0, 2, 1, 3);
    auto* kp = ggml_permute(ctx.get(), k_rope, 0, 2, 1, 3);
    auto* vp = ggml_cont(ctx.get(), ggml_permute(ctx.get(), v, 1, 2, 0, 3));
    auto* kq = ggml_soft_max_ext(ctx.get(), ggml_mul_mat(ctx.get(), kp, qp), nullptr,
                                 1.0f / std::sqrt(static_cast<float>(head_width)), 0.0f);
    auto* kqv = ggml_mul_mat(ctx.get(), vp, kq);
    auto* attn_flat = ggml_cont_2d(ctx.get(), ggml_permute(ctx.get(), kqv, 0, 2, 1, 3),
                                   head_width * head_count, patches);
    auto* attn_out = ggml_add(ctx.get(), projection(impl_->out_weight, *impl_->out_source, attn_flat),
                              impl_->out_bias);
    if (trace) {
        ggml_set_output(attn_out);
    }

    auto* residual = ggml_add(ctx.get(), attn_out, inp);
    auto* ln2 = layer_norm(ctx.get(), residual, impl_->ln2_weight, impl_->ln2_bias);

    // mtmd-graph.cpp build_ffn() without gate: up projection, bias, GELU, down.
    auto* up = ggml_add(ctx.get(), projection(impl_->up_weight, *impl_->up_source, ln2), impl_->up_bias);
    auto* ffn_out = ggml_add(ctx.get(), ggml_mul_mat(ctx.get(), impl_->down_weight,
                                                     ggml_gelu(ctx.get(), up)), impl_->down_bias);
    if (trace) {
        ggml_set_output(ffn_out);
    }

    auto* layer_out = ggml_add(ctx.get(), residual, ffn_out);
    ggml_build_forward_expand(graph, layer_out);

    const Gallocr gallocr(ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(gallocr.get(), graph)) {
        throw std::runtime_error("ggml vision block allocation failed");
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
        throw std::runtime_error("ggml vision block compute failed");
    }

    if (trace) {
        trace->positions = positions;
        trace_floats(trace->ln1, ln1, patches * embedding_width);
        trace_floats(trace->q_rope, q_rope, patches * head_width * head_count);
        trace_floats(trace->k_rope, k_rope, patches * head_width * head_count);
        trace_floats(trace->attention, attn_out, patches * embedding_width);
        trace_floats(trace->ffn, ffn_out, patches * embedding_width);
    }

    // The layer output is contiguous {1152, patches}, so the flat read is
    // patch-major: column[patch * 1152 + channel].
    std::vector<float> result(patches * embedding_width);
    std::memcpy(result.data(), layer_out->data, result.size() * sizeof(float));
    return result;
}

} // namespace gfx900
