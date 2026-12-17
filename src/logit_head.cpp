#include "logit_head.hpp"

#include "cpu_matvec.hpp"
#include "hip_experts.hpp"
#include "model_tensor.hpp"

namespace gfx900 {

LogitHead::LogitHead(const GgufFile& weights, HipExperts* hip)
    : mixer_(weights), projection_(require_tensor(weights, "output.weight", 14, {model_width, vocab})), hip_(hip) {
    if (hip_) hip_->register_head(projection_);
}

std::array<float, model_width> LogitHead::mix(const ResidualStreams& residual) const {
    return mixer_.mix(residual).input;
}

void LogitHead::project(std::span<const float, model_width> input, std::span<float> output) const {
    if (hip_) {
        hip_->project_head(projection_, input, output);
    } else {
        cpu_matvec(projection_, input, output);
    }
}

} // namespace gfx900
