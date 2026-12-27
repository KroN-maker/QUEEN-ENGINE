#pragma once

#include <vector>

namespace queen::neural {

using NormMatrix = std::vector<std::vector<float>>;

struct RmsNormGradients {
    NormMatrix input_gradients;
    std::vector<float> scale_gradients;
};

// Backpropagates through row-wise RMSNorm:
// y = x * rsqrt(mean(x*x) + epsilon) * scale.
// Each row is normalized independently; scale gradients accumulate over rows.
[[nodiscard]] RmsNormGradients rms_norm_backward(
    const NormMatrix& inputs,
    const std::vector<float>& scale,
    const NormMatrix& output_gradients,
    float epsilon = 1.0e-5F);

} // namespace queen::neural
