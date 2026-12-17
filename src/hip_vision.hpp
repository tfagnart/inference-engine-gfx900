#pragma once

#include <cstddef>
#include <exception>
#include <memory>
#include <vector>

#include "gguf.hpp"

struct ggml_context;
struct ggml_tensor;

namespace gfx900 {

class HipVision;

// Per-node state passed as ggml_custom_4d userdata. The vector of nodes must
// outlive ggml_graph_compute and is also the ggml_cplan.abort_callback data.
struct HipVisionNode {
    HipVision* backend;      // owning backend, outlives the compute
    const void* weights;     // device pointer of the uploaded GGUF weight bytes
    std::size_t width;       // dot width, a multiple of QK8_0
    std::size_t rows;        // weight rows
    std::exception_ptr error; // captured inside the C callback, never thrown through it
};

// C-facing entry points for ggml_custom_4d (n_tasks = 1) and
// ggml_cplan.abort_callback. The compute callback catches every exception into
// the node; the abort callback stops the remaining nodes of
// the graph. Neither ever lets an exception cross the C callback boundary.
void hip_vision_compute(ggml_tensor* dst, int ith, int nth, void* userdata);
bool hip_vision_abort(void* data);

// Optional GPU path for the Q8_0 vision projections (VisionBlock attn_qkv,
// attn_out, ffn_up and VisionEncoder mm.0, mm.2). The Q8_0 x Q8_0 kernel and the
// host-side row quantization were validated bit for bit against the pinned CPU
// graph on gfx900 (tools/reference/VEGA.md). Not copyable or movable.
//
// Construction requires a gfx900 device and the pinned AVX2/FMA ggml CPU build.
// Use from one thread; this backend and the GGUFs must outlive every graph
// compute that references its weights.
class HipVision {
public:
    HipVision();
    ~HipVision();

    HipVision(const HipVision&) = delete;
    HipVision& operator=(const HipVision&) = delete;

    // True for a rank-2 Q8_0 tensor with a QK8_0-aligned width that this class holds.
    static bool supports(const GgufTensor& tensor) noexcept;

    // Uploads the whole tensor to VRAM once per descriptor.
    void register_weights(const GgufTensor& tensor);

    // Replaces one ggml_mul_mat of a registered Q8_0 weight against a contiguous
    // F32 activation {width, count}: returns the custom node's F32 result tensor
    // {rows, count}, filled by the validated kernel without bias. Appends the node
    // state to `nodes`, which must outlive the ggml_graph_compute call. Throws
    // std::runtime_error on invalid shapes or an unregistered tensor.
    ggml_tensor* project(ggml_context* ctx, const GgufTensor& weight, ggml_tensor* input,
                         std::vector<std::unique_ptr<HipVisionNode>>& nodes);

    // Rethrows the first node exception captured after ggml_graph_compute.
    void rethrow(const std::vector<std::unique_ptr<HipVisionNode>>& nodes) const;

    // Resident weight bytes and tensor count after registration.
    std::size_t resident_bytes() const noexcept;
    std::size_t resident_tensors() const noexcept;

private:
    // Runs inside hip_vision_compute on the graph thread: quantizes each
    // activation row to Q8_0 with the pinned CPU traits, launches the validated
    // kernel over the shared scratch and copies the floats into dst->data.
    void run(ggml_tensor* dst, HipVisionNode* node);
    friend void hip_vision_compute(ggml_tensor* dst, int ith, int nth, void* userdata);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gfx900
