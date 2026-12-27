#pragma once

#include <vector>

namespace queen::neural {

using ResidualMatrix = std::vector<std::vector<float>>;

struct ResidualGradients {
    ResidualMatrix skip_gradients;
    ResidualMatrix branch_gradients;
};

// Backpropagates through y = skip + branch.
// The upstream gradient is copied to both inputs because d(y)/d(skip) =
// d(y)/d(branch) = 1 element-wise.
[[nodiscard]] ResidualGradients residual_add_backward(
    const ResidualMatrix& skip_inputs,
    const ResidualMatrix& branch_outputs,
    const ResidualMatrix& output_gradients);

} // namespace queen::neural
