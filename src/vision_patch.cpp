#include "vision_patch.hpp"

#include "ggml.h"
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

// Portions derived from llama.cpp tools/mtmd (mtmd-graph.cpp
// resize_position_embeddings / build_inp_temporal_merge, models/qwen3vl.cpp
// spatial merge and position add, mtmd-impl.h tensor names) for the Qwen3-VL
// still-image path.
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
constexpr std::size_t patch_size = 16;
constexpr std::size_t native_side = 48;
constexpr std::size_t arena_slack = 1024 * 1024; // ggml graph and tensor descriptors

const GgufTensor& require_tensor(const GgufFile& projector, std::string_view name) {
    try {
        return projector.tensor(name);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument(std::string("missing projector tensor: ") + std::string(name));
    }
}

const GgufTensor& require_f32(const GgufFile& projector, std::string_view name,
                              std::initializer_list<std::uint64_t> shape) {
    const auto& tensor = require_tensor(projector, name);
    if (tensor.type != GGML_TYPE_F32 || !std::ranges::equal(tensor.shape, shape)) {
        throw std::invalid_argument(std::string(name) + ": unexpected type or shape");
    }
    return tensor; // GgufFile has already validated the byte range for this type and shape.
}

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

std::size_t arena_size(std::size_t patches, std::size_t copies) {
    const auto bytes_per_patch = embedding_width * sizeof(float) * copies;
    if (patches > (std::numeric_limits<std::size_t>::max() - arena_slack) / bytes_per_patch) {
        throw std::invalid_argument("patch grid too large for ggml");
    }
    return patches * bytes_per_patch + arena_slack;
}

void compute(ggml_context* ctx, ggml_tensor* output) {
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    const unsigned hw = std::thread::hardware_concurrency();
    const int threads = hw > 0 ? static_cast<int>(std::min<unsigned>(hw, 16)) : 1;
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml vision compute failed");
    }
}

// Group four patch rows in TL, TR, BL, BR order without reducing their number.
ggml_tensor* spatial_merge(ggml_context* ctx, ggml_tensor* flat, std::int64_t patches_x, std::int64_t patches_y) {
    auto* merged = ggml_cont_4d(ctx, flat, embedding_width * 2, patches_x / 2, patches_y, 1);
    merged = ggml_reshape_4d(ctx, merged, embedding_width * 2, patches_x / 2, 2, patches_y / 2);
    merged = ggml_permute(ctx, merged, 0, 2, 1, 3);
    return ggml_cont_3d(ctx, merged, embedding_width, patches_x * patches_y, 1);
}

// mtmd-graph.cpp resize_position_embeddings: the native 48x48 grid is used as-is,
// otherwise bilinear interpolation with align_corners onto the patch grid.
ggml_tensor* learned_positions(ggml_context* ctx, ggml_tensor* pos_embd,
                                std::int64_t patches_x, std::int64_t patches_y) {
    if (patches_x == native_side && patches_y == native_side) {
        return pos_embd;
    }
    auto* pos = ggml_reshape_3d(ctx, pos_embd, embedding_width, native_side, native_side);
    pos = ggml_permute(ctx, pos, 2, 0, 1, 3);
    pos = ggml_interpolate(ctx, pos, patches_x, patches_y, embedding_width, 1,
                           static_cast<std::uint32_t>(GGML_SCALE_MODE_BILINEAR) |
                           GGML_SCALE_FLAG_ALIGN_CORNERS);
    pos = ggml_permute(ctx, pos, 1, 2, 0, 3);
    return ggml_cont_2d(ctx, pos, embedding_width, patches_x * patches_y);
}

} // namespace

struct VisionPatch::Impl {
    Context metadata{nullptr, ggml_free};
    ggml_tensor* weight0 = nullptr;
    ggml_tensor* weight1 = nullptr;
    ggml_tensor* patch_bias = nullptr;
    ggml_tensor* pos_embd = nullptr;
};

VisionPatch::VisionPatch(const GgufFile& projector) : impl_(std::make_unique<Impl>()) {
    if (projector.metadata_string("general.architecture") != "clip" ||
        projector.metadata_string("clip.projector_type") != "qwen3vl_merger" ||
        projector.metadata_unsigned("clip.vision.patch_size") != patch_size ||
        projector.metadata_unsigned("clip.vision.spatial_merge_size") != 2) {
        throw std::invalid_argument("expected a Qwen3-VL projector with 16x16 patches and 2x2 merge");
    }
    impl_->metadata.reset(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    auto* ctx = impl_->metadata.get();
    const auto borrow = [&](std::string_view name, std::initializer_list<std::uint64_t> shape) {
        const auto& weights = require_f32(projector, name, shape);
        std::int64_t dimensions[GGML_MAX_DIMS] = {1, 1, 1, 1};
        std::ranges::copy(shape, dimensions);
        auto* tensor = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(shape.size()), dimensions);
        ggml_set_name(tensor, weights.name.c_str());
        tensor->data = const_cast<std::byte*>(weights.bytes.data());
        return tensor;
    };
    impl_->weight0 = borrow("v.patch_embd.weight", {patch_size, patch_size, 3, embedding_width});
    impl_->weight1 = borrow("v.patch_embd.weight.1", {patch_size, patch_size, 3, embedding_width});
    impl_->patch_bias = borrow("v.patch_embd.bias", {embedding_width});
    impl_->pos_embd = borrow("v.position_embd.weight", {embedding_width, native_side * native_side});
}

VisionPatch::~VisionPatch() = default;

std::vector<float> VisionPatch::project(const VisionImage& image) const {
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    if (image.width == 0 || image.height == 0 ||
        image.width % (patch_size * 2) != 0 || image.height % (patch_size * 2) != 0) {
        throw std::invalid_argument("vision image dimensions must be non-zero multiples of 32");
    }
    if (image.height > max / image.width) {
        throw std::invalid_argument("vision image dimensions overflow");
    }
    const std::size_t pixels = image.width * image.height;
    if (pixels > max / 3 || image.rgb.size() != pixels * 3) {
        throw std::invalid_argument("rgb buffer does not match image dimensions");
    }

    const std::size_t patches_x = image.width / patch_size;
    const std::size_t patches_y = image.height / patch_size;
    const std::size_t patches = patches_x * patches_y;

    // shortcut: the serial graph keeps eight embedding buffers' worth of temporaries;
    // use ggml's graph allocator when combining the stages for throughput.
    const Context ctx(ggml_init({arena_size(patches, 8), nullptr, false}), ggml_free);

    // mtmd-subcontext.cpp encode(): planar F32 conv input, de-interleaved from
    // the pixel-major rgb buffer (dst[c * pixels + y * width + x]).
    auto* inp = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, image.width, image.height, 3, 1);
    float* planar = static_cast<float*>(inp->data);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        planar[pixel] = image.rgb[pixel * 3];
        planar[pixels + pixel] = image.rgb[pixel * 3 + 1];
        planar[2 * pixels + pixel] = image.rgb[pixel * 3 + 2];
    }

    // mtmd-graph.cpp build_inp_temporal_merge() still-image path: both 16x16 convs
    // on the same input, summed in F32.
    auto* first = ggml_conv_2d(ctx.get(), impl_->weight0, inp, patch_size, patch_size, 0, 0, 1, 1);
    auto* second = ggml_conv_2d(ctx.get(), impl_->weight1, inp, patch_size, patch_size, 0, 0, 1, 1);
    auto* sum = ggml_add_inplace(ctx.get(), first, second);

    // mtmd models/qwen3vl.cpp: permute to [c, w, h, b], then spatial merge, then bias.
    auto* merged = spatial_merge(ctx.get(), ggml_permute(ctx.get(), sum, 1, 2, 0, 3),
                                  patches_x, patches_y);
    auto* biased = ggml_add_inplace(ctx.get(), merged, impl_->patch_bias);
    compute(ctx.get(), biased);

    // The merged tensor is contiguous {1152, patches, 1, 1}, so the flat read is
    // token-major: row[token * 1152 + channel].
    std::vector<float> result(patches * embedding_width);
    std::memcpy(result.data(), biased->data, result.size() * sizeof(float));
    return result;
}

void VisionPatch::add_positions(std::span<float> rows, std::size_t patches_x, std::size_t patches_y) const {
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    if (patches_x == 0 || patches_y == 0 || patches_x % 2 != 0 || patches_y % 2 != 0) {
        throw std::invalid_argument("patch counts must be non-zero and even");
    }
    if (patches_x > max / patches_y) {
        throw std::invalid_argument("patch counts overflow");
    }
    const std::size_t patches = patches_x * patches_y;
    const auto bytes = arena_size(patches, 5);
    if (rows.size() != patches * embedding_width) {
        throw std::invalid_argument("rows size does not match patch counts");
    }

    // Five buffers cover the rows descriptor's backing allocation and the four copies
    // in the interpolation and spatial reorder.
    const Context ctx(ggml_init({bytes, nullptr, false}), ggml_free);

    auto* rows_tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, embedding_width, patches);
    rows_tensor->data = rows.data();

    auto* grid = learned_positions(ctx.get(), impl_->pos_embd, patches_x, patches_y);
    auto* positions = spatial_merge(ctx.get(), grid, patches_x, patches_y);
    compute(ctx.get(), ggml_add_inplace(ctx.get(), rows_tensor, positions));
}

} // namespace gfx900
