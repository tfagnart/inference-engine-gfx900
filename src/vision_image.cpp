#include "vision_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Portions derived from llama.cpp tools/mtmd (mtmd-image.cpp img_tool::
// resize_pillow / calc_size_preserved_ratio, mtmd-impl.h from_u8/normalize,
// mtmd-model.cpp Qwen3-VL hparams) for the Qwen3-VL still-image path.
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

// Defaults from mtmd-model.cpp set_limit_image_tokens(8, 4096) +
// set_default_max_tokens(46*46) with patch_area = (16*2)^2 = 1024.
constexpr std::uint64_t default_min_pixels = 8192;     // 8 * 1024
constexpr std::uint64_t default_max_pixels = 2166784;  // 46 * 46 * 1024
// CPU vision attention is quadratic in patches; cap the prepared size so one
// image stays within a few seconds and a bounded arena on the serving box.
constexpr std::uint64_t cpu_max_pixels = 512 * 512;

struct ImageSize {
    int width;
    int height;
};

// "smart_resize" from transformers / mtmd calc_size_preserved_ratio with
// align_size = patch_size * spatial_merge_size and Python round() (half-to-even).
ImageSize smart_resize(int width, int height, int align, int min_pixels, int max_pixels) {
    auto round_by_factor = [align](float x) {
        return static_cast<int>(std::nearbyint(x / static_cast<float>(align))) * align;
    };
    auto ceil_by_factor = [align](float x) {
        return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align;
    };
    auto floor_by_factor = [align](float x) {
        return static_cast<int>(std::floor(x / static_cast<float>(align))) * align;
    };

    int w_bar = std::max(align, round_by_factor(static_cast<float>(width)));
    int h_bar = std::max(align, round_by_factor(static_cast<float>(height)));

    const long long area = static_cast<long long>(h_bar) * w_bar;
    if (area > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * width / static_cast<float>(max_pixels));
        h_bar = std::max(align, floor_by_factor(height / beta));
        w_bar = std::max(align, floor_by_factor(width / beta));
    } else if (area < min_pixels) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(height) * width));
        h_bar = ceil_by_factor(height * beta);
        w_bar = ceil_by_factor(width * beta);
    }
    return {w_bar, h_bar};
}

// Pillow-compatible separable bicubic (a = -0.5) resize of u8 RGB with 22-bit
// fixed-point weights: horizontal pass then vertical pass, each clamped/rounded
// per pass. Same arithmetic as mtmd resize_pillow (PAD_NONE, no torchvision
// int16 weights), reduced to the bicubic-only case.
void resize_bicubic(std::span<const std::uint8_t> in, int src_w, int src_h, int dst_w, int dst_h,
                    std::vector<std::uint8_t>& out) {
    // 32 (int32) - 8 (u8 pixels) - 2 (accumulation headroom) fractional bits
    constexpr int precision_bits = 22;
    constexpr double support = 2.0; // bicubic filter radius

    auto resample_filter = [](double x) -> double {
        constexpr double a = -0.5;
        x = std::abs(x);
        if (x < 1.0) {
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        }
        if (x < 2.0) {
            return (((x - 5) * x + 8) * x - 4) * a;
        }
        return 0.0;
    };

    auto clip8 = [](int v) -> std::uint8_t {
        if (v < 0) {
            return 0;
        }
        if (v > 255) {
            return 255;
        }
        return static_cast<std::uint8_t>(v);
    };

    // Per-output-pixel input range [xmin, xmin+xcnt) and normalized weights
    // quantized to precision_bits. Downscaling widens the filter (antialias);
    // upsampling keeps filterscale = 1 to maintain sharpness.
    auto precompute_weights = [&](int in_size, int out_size, std::vector<int>& bounds,
                                  std::vector<std::int32_t>& weights) -> int {
        const double scale = static_cast<double>(in_size) / out_size;
        const double filterscale = scale < 1.0 ? 1.0 : scale;
        const double kernel_support = support * filterscale;
        const int ksize = static_cast<int>(std::ceil(kernel_support)) * 2 + 1;

        bounds.assign(static_cast<std::size_t>(out_size) * 2, 0);
        std::vector<double> pre(static_cast<std::size_t>(out_size) * ksize, 0.0);

        for (int xx = 0; xx < out_size; ++xx) {
            const double center = (xx + 0.5) * scale;
            const double ss = 1.0 / filterscale;
            double ww = 0.0;

            int xmin = static_cast<int>(center - kernel_support + 0.5);
            if (xmin < 0) {
                xmin = 0;
            }
            int xmax = static_cast<int>(center + kernel_support + 0.5);
            if (xmax > in_size) {
                xmax = in_size;
            }
            xmax -= xmin;

            for (int x = 0; x < xmax; ++x) {
                const double w = resample_filter((x + xmin - center + 0.5) * ss);
                pre[static_cast<std::size_t>(xx) * ksize + x] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int x = 0; x < xmax; ++x) {
                    pre[static_cast<std::size_t>(xx) * ksize + x] /= ww;
                }
            }

            bounds[static_cast<std::size_t>(xx) * 2 + 0] = xmin;
            bounds[static_cast<std::size_t>(xx) * 2 + 1] = xmax;
        }

        weights.assign(static_cast<std::size_t>(out_size) * ksize, 0);
        const double fxp_scale = std::ldexp(1.0, precision_bits);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            // Pillow adds +/-0.5 then truncates toward zero; std::round would round twice
            const double rounded = pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5);
            weights[i] = static_cast<std::int32_t>(rounded);
        }
        return ksize;
    };

    auto resample_horizontal = [&](int ksize, const std::vector<int>& bounds,
                                   const std::vector<std::int32_t>& weights) {
        std::vector<std::uint8_t> tmp(static_cast<std::size_t>(dst_w) * src_h * 3);
        for (int yy = 0; yy < src_h; ++yy) {
            const std::uint8_t* src_row = in.data() + static_cast<std::size_t>(yy) * src_w * 3;
            std::uint8_t* dst_row = tmp.data() + static_cast<std::size_t>(yy) * dst_w * 3;
            for (int xx = 0; xx < dst_w; ++xx) {
                const int xmin = bounds[static_cast<std::size_t>(xx) * 2 + 0];
                const int xcnt = bounds[static_cast<std::size_t>(xx) * 2 + 1];
                const std::int32_t* k = &weights[static_cast<std::size_t>(xx) * ksize];
                const std::uint8_t* p = src_row + static_cast<std::size_t>(xmin) * 3;

                std::int32_t ss0 = 1 << (precision_bits - 1);
                std::int32_t ss1 = 1 << (precision_bits - 1);
                std::int32_t ss2 = 1 << (precision_bits - 1);
                for (int x = 0; x < xcnt; ++x) {
                    ss0 += p[0] * k[x];
                    ss1 += p[1] * k[x];
                    ss2 += p[2] * k[x];
                    p += 3;
                }
                dst_row[static_cast<std::size_t>(xx) * 3 + 0] = clip8(ss0 >> precision_bits);
                dst_row[static_cast<std::size_t>(xx) * 3 + 1] = clip8(ss1 >> precision_bits);
                dst_row[static_cast<std::size_t>(xx) * 3 + 2] = clip8(ss2 >> precision_bits);
            }
        }
        return tmp;
    };

    auto resample_vertical = [&](const std::uint8_t* src, int in_nx, int ksize,
                                 const std::vector<int>& bounds, const std::vector<std::int32_t>& weights) {
        const std::size_t row_elems = static_cast<std::size_t>(in_nx) * 3;
        std::vector<std::uint8_t> tmp(row_elems * dst_h);
        std::vector<std::int32_t> acc(row_elems);
        for (int yy = 0; yy < dst_h; ++yy) {
            const int ymin = bounds[static_cast<std::size_t>(yy) * 2 + 0];
            const int ycnt = bounds[static_cast<std::size_t>(yy) * 2 + 1];
            const std::int32_t* k = &weights[static_cast<std::size_t>(yy) * ksize];

            std::fill(acc.begin(), acc.end(), 1 << (precision_bits - 1));
            for (int y = 0; y < ycnt; ++y) {
                const std::uint8_t* src_row = src + static_cast<std::size_t>(ymin + y) * row_elems;
                const std::int32_t w = k[y];
                for (std::size_t i = 0; i < row_elems; ++i) {
                    acc[i] += src_row[i] * w;
                }
            }
            std::uint8_t* dst_row = tmp.data() + static_cast<std::size_t>(yy) * row_elems;
            for (std::size_t i = 0; i < row_elems; ++i) {
                dst_row[i] = clip8(acc[i] >> precision_bits);
            }
        }
        return tmp;
    };

    const bool need_horizontal = dst_w != src_w;
    const bool need_vertical = dst_h != src_h;
    std::vector<int> bounds_h, bounds_v;
    std::vector<std::int32_t> weights_h, weights_v;
    const int ksize_h = need_horizontal ? precompute_weights(src_w, dst_w, bounds_h, weights_h) : 0;
    const int ksize_v = need_vertical ? precompute_weights(src_h, dst_h, bounds_v, weights_v) : 0;

    if (need_horizontal && need_vertical) {
        auto temp = resample_horizontal(ksize_h, bounds_h, weights_h);
        out = resample_vertical(temp.data(), dst_w, ksize_v, bounds_v, weights_v);
    } else if (need_horizontal) {
        out = resample_horizontal(ksize_h, bounds_h, weights_h);
    } else {
        out = resample_vertical(in.data(), src_w, ksize_v, bounds_v, weights_v);
    }
}

} // namespace

VisionImage VisionPreprocessor::prepare(std::span<const std::uint8_t> rgb, std::size_t width,
                                        std::size_t height) const {
    // Match mtmd_image_size's dimension limit before multiplying or narrowing.
    constexpr std::size_t max_input_edge = 46000;
    if (width == 0 || height == 0 || width > max_input_edge || height > max_input_edge) {
        throw std::invalid_argument("vision image edges must be within 1..46000 pixels");
    }
    if (rgb.size() != width * height * 3) {
        throw std::invalid_argument("vision image buffer does not match width * height * 3");
    }

    const ImageSize target = smart_resize(static_cast<int>(width), static_cast<int>(height), 32,
                                          min_pixels_, max_pixels_);
    if (target.width <= 0 || target.width > 65536 || target.height <= 0 || target.height > 65536) {
        throw std::runtime_error("resize target " + std::to_string(target.width) + "x" +
                                 std::to_string(target.height) + " is out of range (max 65536)");
    }

    std::vector<std::uint8_t> resized;
    if (target.width != static_cast<int>(width) || target.height != static_cast<int>(height)) {
        resize_bicubic(rgb, static_cast<int>(width), static_cast<int>(height), target.width, target.height, resized);
        rgb = resized;
    }

    VisionImage image;
    image.width = static_cast<std::size_t>(target.width);
    image.height = static_cast<std::size_t>(target.height);
    image.rgb.resize(rgb.size());
    for (std::size_t i = 0; i < image.rgb.size(); ++i) {
        const std::size_t c = i % 3;
        image.rgb[i] = (static_cast<float>(rgb[i]) / 255.0f - mean_[c]) / std_dev_[c];
    }
    return image;
}

VisionPreprocessor::VisionPreprocessor(const GgufFile& projector) {
    if (projector.metadata_string("general.architecture") != "clip") {
        throw std::runtime_error("unsupported projector: general.architecture is not \"clip\"");
    }
    if (projector.metadata_string("clip.projector_type") != "qwen3vl_merger") {
        throw std::runtime_error("unsupported projector: clip.projector_type is not qwen3vl_merger");
    }
    if (projector.metadata_unsigned("clip.vision.patch_size") != 16) {
        throw std::runtime_error("unsupported projector: clip.vision.patch_size must be 16");
    }
    if (projector.metadata_unsigned("clip.vision.spatial_merge_size") != 2) {
        throw std::runtime_error("unsupported projector: clip.vision.spatial_merge_size must be 2");
    }

    const auto mean = projector.metadata_float32_array("clip.vision.image_mean");
    const auto std_dev = projector.metadata_float32_array("clip.vision.image_std");
    if (!mean.has_value() || mean->size() != 3 || !std_dev.has_value() || std_dev->size() != 3) {
        throw std::runtime_error("unsupported projector: clip.vision.image_mean/image_std must be 3-element float arrays");
    }
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite((*mean)[i]) || !std::isfinite((*std_dev)[i]) || (*std_dev)[i] <= 0.f) {
            throw std::runtime_error("unsupported projector: image_mean/image_std must be finite with positive std");
        }
        mean_[i] = (*mean)[i];
        std_dev_[i] = (*std_dev)[i];
    }

    const auto min_pixels = projector.metadata_unsigned("clip.vision.image_min_pixels").value_or(default_min_pixels);
    const auto max_pixels = projector.metadata_unsigned("clip.vision.image_max_pixels").value_or(default_max_pixels);
    if (min_pixels == 0 || max_pixels == 0) {
        throw std::runtime_error("vision image pixel limits must be positive");
    }
    const auto capped_max = std::min({max_pixels, default_max_pixels, cpu_max_pixels});
    min_pixels_ = static_cast<int>(std::min(min_pixels, capped_max));
    max_pixels_ = static_cast<int>(capped_max);
}

} // namespace gfx900
