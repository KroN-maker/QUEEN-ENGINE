#include "queen/neural/linear.hpp"

#include <stdexcept>

namespace queen::neural {

LinearGradients linear_backward(
    const LinearMatrix& inputs,
    const LinearMatrix& weights,
    const LinearMatrix& output_gradients) {
    if (inputs.empty() || weights.empty() ||
        inputs.size() != output_gradients.size() ||
        inputs.front().empty() || weights.front().empty()) {
        throw std::invalid_argument("QUEEN linear backward requires non-empty compatible matrices");
    }

    const std::size_t input_width = inputs.front().size();
    const std::size_t output_width = weights.size();
    for (const auto& row : inputs) {
        if (row.size() != input_width)
            throw std::invalid_argument("QUEEN linear input rows must have equal width");
    }
    for (const auto& row : weights) {
        if (row.size() != input_width)
            throw std::invalid_argument("QUEEN linear weight rows must match input width");
    }
    for (const auto& row : output_gradients) {
        if (row.size() != output_width)
            throw std::invalid_argument("QUEEN linear output gradient width mismatch");
    }

    LinearGradients result;
    result.input_gradients.assign(inputs.size(), std::vector<float>(input_width, 0.0F));
    result.weight_gradients.assign(output_width, std::vector<float>(input_width, 0.0F));
    result.bias_gradients.assign(output_width, 0.0F);

    for (std::size_t row = 0; row < inputs.size(); ++row) {
        for (std::size_t out = 0; out < output_width; ++out) {
            const float gradient = output_gradients[row][out];
            result.bias_gradients[out] += gradient;
            for (std::size_t in = 0; in < input_width; ++in) {
                result.input_gradients[row][in] += weights[out][in] * gradient;
                result.weight_gradients[out][in] += gradient * inputs[row][in];
            }
        }
    }
    return result;
}

} // namespace queen::neural
