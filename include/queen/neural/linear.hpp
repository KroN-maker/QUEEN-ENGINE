#pragma once

#include <vector>

namespace queen::neural {

using LinearMatrix = std::vector<std::vector<float>>;

struct LinearGradients {
    LinearMatrix input_gradients;
    LinearMatrix weight_gradients;
    std::vector<float> bias_gradients;
};

// Backpropagates through y = x * weights^T + bias.
// Matrix rows are examples/tokens; weights are [output_width, input_width].
[[nodiscard]] LinearGradients linear_backward(
    const LinearMatrix& inputs,
    const LinearMatrix& weights,
    const LinearMatrix& output_gradients);

} // namespace queen::neural
