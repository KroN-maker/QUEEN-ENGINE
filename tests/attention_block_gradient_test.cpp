#include "queen/neural/attention_block.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>

namespace {

using queen::neural::AttentionBlockMatrix;
using queen::neural::AttentionBlockParameters;

float objective(const AttentionBlockMatrix& inputs,
                const AttentionBlockParameters& parameters,
                const AttentionBlockMatrix& upstream) {
    const auto forward =
        queen::neural::attention_block_forward(inputs, parameters);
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
    AttentionBlockMatrix inputs{
        {0.2F, -0.3F, 0.7F, 0.1F},
        {0.6F, 0.15F, -0.4F, 0.8F},
        {-0.25F, 0.5F, 0.35F, -0.6F}
    };
    AttentionBlockMatrix upstream{
        {0.4F, -0.2F, 0.3F, 0.5F},
        {-0.1F, 0.6F, 0.2F, -0.4F},
        {0.0F, 0.0F, 0.0F, 0.0F}
    };

    AttentionBlockParameters parameters;
    parameters.attention_head_count = 2;
    parameters.norm_scale = {0.9F, 1.1F, 0.8F, 1.2F};
    parameters.query_weights = {
        {0.35F, -0.12F, 0.18F, 0.22F},
        {-0.16F, 0.42F, 0.11F, -0.08F},
        {0.27F, 0.09F, -0.31F, 0.14F},
        {0.05F, -0.24F, 0.36F, 0.29F}
    };
    parameters.query_bias = {0.03F, -0.02F, 0.01F, 0.04F};
    parameters.key_weights = {
        {-0.21F, 0.17F, 0.32F, -0.09F},
        {0.28F, 0.13F, -0.19F, 0.07F},
        {0.12F, -0.33F, 0.23F, 0.18F},
        {-0.14F, 0.26F, 0.04F, 0.31F}
    };
    parameters.key_bias = {-0.01F, 0.02F, 0.03F, -0.04F};
    parameters.value_weights = {
        {0.24F, 0.08F, -0.17F, 0.29F},
        {-0.05F, 0.34F, 0.16F, -0.22F},
        {0.19F, -0.11F, 0.37F, 0.06F},
        {0.31F, 0.02F, -0.09F, 0.25F}
    };
    parameters.value_bias = {0.02F, 0.01F, -0.03F, 0.04F};
    parameters.output_weights = {
        {0.33F, -0.14F, 0.21F, 0.09F},
        {0.12F, 0.38F, -0.07F, 0.16F},
        {-0.18F, 0.24F, 0.30F, -0.11F},
        {0.06F, -0.27F, 0.13F, 0.35F}
    };
    parameters.output_bias = {0.01F, -0.03F, 0.02F, 0.04F};

    const auto forward =
        queen::neural::attention_block_forward(inputs, parameters);
    const auto gradients =
        queen::neural::attention_block_backward(
            forward.cache, parameters, upstream);
    const auto evaluate = [&]() {
        return objective(inputs, parameters, upstream);
    };

    check_matrix_gradient(inputs, gradients.input_gradients, evaluate);
    check_vector_gradient(parameters.norm_scale,
                          gradients.norm_scale_gradients, evaluate);
    check_matrix_gradient(parameters.query_weights,
                          gradients.query_weight_gradients, evaluate);
    check_vector_gradient(parameters.query_bias,
                          gradients.query_bias_gradients, evaluate);
    check_matrix_gradient(parameters.key_weights,
                          gradients.key_weight_gradients, evaluate);
    check_vector_gradient(parameters.key_bias,
                          gradients.key_bias_gradients, evaluate);
    check_matrix_gradient(parameters.value_weights,
                          gradients.value_weight_gradients, evaluate);
    check_vector_gradient(parameters.value_bias,
                          gradients.value_bias_gradients, evaluate);
    check_matrix_gradient(parameters.output_weights,
                          gradients.output_weight_gradients, evaluate);
    check_vector_gradient(parameters.output_bias,
                          gradients.output_bias_gradients, evaluate);

    // Every future-token probability is exactly zero under the causal mask.
    for (const auto& head : forward.cache.attention_probabilities) {
        for (std::size_t row = 0; row < head.size(); ++row) {
            for (std::size_t col = row + 1U; col < head[row].size(); ++col) {
                assert(head[row][col] == 0.0F);
            }
        }
    }

    // Changing the final token cannot change any earlier output.
    AttentionBlockMatrix changed_future = inputs;
    changed_future[2][0] += 3.0F;
    changed_future[2][1] -= 2.0F;
    const auto changed_forward =
        queen::neural::attention_block_forward(changed_future, parameters);
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 4; ++col) {
            assert(std::fabs(forward.outputs[row][col] -
                             changed_forward.outputs[row][col]) < 1.0e-6F);
        }
    }

    // Since the objective has no loss on the final position, and future
    // positions are masked, that position must receive no input gradient.
    for (float gradient : gradients.input_gradients[2]) {
        assert(std::fabs(gradient) < 2.0e-5F);
    }
    return 0;
}
