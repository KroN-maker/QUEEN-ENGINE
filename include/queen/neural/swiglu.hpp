#pragma once

#include <vector>

namespace queen::neural {

using SwiGLUMatrix = std::vector<std::vector<float>>;

struct SwiGLUGradients {
    SwiGLUMatrix gate_gradients;
    SwiGLUMatrix up_gradients;
};

// Backpropagates through SwiGLU(gate, up) = SiLU(gate) * up.
[[nodiscard]] SwiGLUGradients swiglu_backward(
    const SwiGLUMatrix& gate_inputs,
    const SwiGLUMatrix& up_inputs,
    const SwiGLUMatrix& output_gradients);

} // namespace queen::neural
