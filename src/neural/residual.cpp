#include "queen/neural/residual.hpp"

#include <stdexcept>

namespace queen::neural {

ResidualGradients residual_add_backward(
    const ResidualMatrix& skip_inputs,
    const ResidualMatrix& branch_outputs,
    const ResidualMatrix& output_gradients) {
    if (skip_inputs.empty() || skip_inputs.size() != branch_outputs.size() ||
        skip_inputs.size() != output_gradients.size() || skip_inputs.front().empty()) {
        throw std::invalid_argument(
            "QUEEN residual backward requires non-empty compatible matrices");
    }

    const std::size_t width = skip_inputs.front().size();
    for (std::size_t row = 0; row < skip_inputs.size(); ++row) {
        if (skip_inputs[row].size() != width ||
            branch_outputs[row].size() != width ||
            output_gradients[row].size() != width) {
            throw std::invalid_argument(
                "QUEEN residual matrices must have matching rectangular shapes");
        }
    }

    return ResidualGradients{output_gradients, output_gradients};
}

} // namespace queen::neural
