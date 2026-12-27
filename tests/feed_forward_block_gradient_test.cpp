#include "queen/neural/feed_forward_block.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>

namespace {

using queen::neural::FeedForwardBlockParameters;
using queen::neural::FeedForwardMatrix;

float objective(const FeedForwardMatrix& inputs,
                const FeedForwardBlockParameters& parameters,
                const FeedForwardMatrix& upstream) {
    const auto forward =
        queen::neural::feed_forward_block_forward(inputs, parameters);
    float value = 0.0F;
    for (std::size_t row = 0; row < forward.outputs.size(); ++row) {
        for (std::size_t col = 0; col < forward.outputs[row].size(); ++col) {
            value += forward.outputs[row][col] * upstream[row][col];
        }
    }
    return value;
}

template <typename Matrix, typename Objective>
void check_matrix_gradient(Matrix& values, const Matrix& gradients,
                           Objective evaluate) {
    constexpr float step = 1.0e-3F;
    constexpr float tolerance = 8.0e-3F;
    for (std::size_t row = 0; row < values.size(); ++row) {
        for (std::size_t col = 0; col < values[row].size(); ++col) {
            const float original = values[row][col];
            values[row][col] = original + step;
            const float plus = evaluate();
            values[row][col] = original - step;
            const float minus = evaluate();
            values[row][col] = original;
            const float numeric = (plus - minus) / (2.0F * step);
            assert(std::fabs(numeric - gradients[row][col]) < tolerance);
        }
    }
}

template <typename Vector, typename Objective>
void check_vector_gradient(Vector& values, const Vector& gradients,
                           Objective evaluate) {
    constexpr float step = 1.0e-3F;
    constexpr float tolerance = 8.0e-3F;
    for (std::size_t index = 0; index < values.size(); ++index) {
        const float original = values[index];
        values[index] = original + step;
        const float plus = evaluate();
        values[index] = original - step;
        const float minus = evaluate();
        values[index] = original;
        const float numeric = (plus - minus) / (2.0F * step);
        assert(std::fabs(numeric - gradients[index]) < tolerance);
    }
}

} // namespace

int main() {
    FeedForwardMatrix inputs{{0.2F, -0.3F}, {0.7F, 0.1F}};
    FeedForwardMatrix upstream{{0.4F, -0.8F}, {-0.2F, 0.6F}};

    FeedForwardBlockParameters parameters;
    parameters.norm_scale = {0.9F, 1.1F};
    parameters.gate_weights = {
        {0.4F, -0.2F}, {-0.3F, 0.6F}, {0.2F, 0.5F}};
    parameters.gate_bias = {0.05F, -0.1F, 0.02F};
    parameters.up_weights = {
        {-0.2F, 0.3F}, {0.5F, -0.4F}, {0.1F, 0.25F}};
    parameters.up_bias = {-0.03F, 0.04F, 0.08F};
    parameters.down_weights = {
        {0.4F, -0.3F, 0.2F}, {-0.5F, 0.7F, 0.1F}};
    parameters.down_bias = {0.03F, -0.04F};
    parameters.norm_epsilon = 1.0e-5F;

    const auto forward =
        queen::neural::feed_forward_block_forward(inputs, parameters);
    const auto gradients =
        queen::neural::feed_forward_block_backward(
            forward.cache, parameters, upstream);

    const auto evaluate = [&]() {
        return objective(inputs, parameters, upstream);
    };

    check_matrix_gradient(inputs, gradients.input_gradients, evaluate);
    check_vector_gradient(parameters.norm_scale,
                          gradients.norm_scale_gradients, evaluate);
    check_matrix_gradient(parameters.gate_weights,
                          gradients.gate_weight_gradients, evaluate);
    check_vector_gradient(parameters.gate_bias,
                          gradients.gate_bias_gradients, evaluate);
    check_matrix_gradient(parameters.up_weights,
                          gradients.up_weight_gradients, evaluate);
    check_vector_gradient(parameters.up_bias,
                          gradients.up_bias_gradients, evaluate);
    check_matrix_gradient(parameters.down_weights,
                          gradients.down_weight_gradients, evaluate);
    check_vector_gradient(parameters.down_bias,
                          gradients.down_bias_gradients, evaluate);
    return 0;
}
