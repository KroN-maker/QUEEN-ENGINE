#include "queen/neural/swiglu.hpp"

#include <cmath>
#include <stdexcept>

namespace queen::neural {

SwiGLUGradients swiglu_backward(
    const SwiGLUMatrix& gate_inputs,
    const SwiGLUMatrix& up_inputs,
    const SwiGLUMatrix& output_gradients) {
    if (gate_inputs.empty() || gate_inputs.size() != up_inputs.size() ||
        gate_inputs.size() != output_gradients.size() || gate_inputs.front().empty()) {
        throw std::invalid_argument("QUEEN SwiGLU backward requires non-empty compatible matrices");
    }

    const std::size_t width = gate_inputs.front().size();
    for (std::size_t row = 0; row < gate_inputs.size(); ++row) {
        if (gate_inputs[row].size() != width ||
            up_inputs[row].size() != width ||
            output_gradients[row].size() != width) {
            throw std::invalid_argument("QUEEN SwiGLU matrices must have matching rectangular shapes");
        }
    }

    SwiGLUGradients result;
    result.gate_gradients.assign(gate_inputs.size(), std::vector<float>(width, 0.0F));
    result.up_gradients.assign(gate_inputs.size(), std::vector<float>(width, 0.0F));

    for (std::size_t row = 0; row < gate_inputs.size(); ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            const float x = gate_inputs[row][col];
            const float sigmoid = 1.0F / (1.0F + std::exp(-x));
            const float silu = x * sigmoid;
            const float silu_derivative = sigmoid * (1.0F + x * (1.0F - sigmoid));
            const float upstream = output_gradients[row][col];

            result.gate_gradients[row][col] =
                upstream * up_inputs[row][col] * silu_derivative;
            result.up_gradients[row][col] = upstream * silu;
        }
    }
    return result;
}

} // namespace queen::neural
