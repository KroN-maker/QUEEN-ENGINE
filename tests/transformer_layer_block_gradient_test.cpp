#include "queen/neural/transformer_layer_block.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>

namespace {

using queen::neural::AttentionBlockMatrix;
using queen::neural::TransformerLayerBlockParameters;

float objective(const AttentionBlockMatrix& inputs,
                const TransformerLayerBlockParameters& parameters,
                const AttentionBlockMatrix& upstream) {
    const auto forward =
        queen::neural::transformer_layer_block_forward(inputs, parameters);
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
    constexpr float tolerance = 1.2e-2F;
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
    constexpr float tolerance = 1.2e-2F;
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
        {0.25F, -0.4F},
        {0.6F, 0.15F}
    };
    AttentionBlockMatrix upstream{
        {0.35F, -0.2F},
        {-0.1F, 0.45F}
    };

    TransformerLayerBlockParameters parameters;
    auto& attention = parameters.attention;
    attention.attention_head_count = 1;
    attention.norm_scale = {0.95F, 1.08F};
    attention.query_weights = {{0.3F, -0.2F}, {0.1F, 0.4F}};
    attention.query_bias = {0.02F, -0.03F};
    attention.key_weights = {{-0.15F, 0.25F}, {0.35F, 0.12F}};
    attention.key_bias = {-0.01F, 0.025F};
    attention.value_weights = {{0.2F, 0.1F}, {-0.3F, 0.4F}};
    attention.value_bias = {0.015F, -0.02F};
    attention.output_weights = {{0.4F, -0.2F}, {0.15F, 0.3F}};
    attention.output_bias = {0.01F, 0.025F};

    auto& feed_forward = parameters.feed_forward;
    feed_forward.norm_scale = {1.05F, 0.95F};
    feed_forward.gate_weights = {
        {0.4F, -0.3F},
        {-0.2F, 0.5F},
        {0.25F, 0.1F}
    };
    feed_forward.gate_bias = {0.03F, -0.02F, 0.015F};
    feed_forward.up_weights = {
        {-0.3F, 0.2F},
        {0.45F, -0.15F},
        {0.1F, 0.35F}
    };
    feed_forward.up_bias = {-0.01F, 0.025F, 0.02F};
    feed_forward.down_weights = {
        {0.3F, -0.2F, 0.25F},
        {-0.15F, 0.4F, 0.2F}
    };
    feed_forward.down_bias = {0.015F, -0.025F};

    const auto forward =
        queen::neural::transformer_layer_block_forward(inputs, parameters);
    const auto gradients =
        queen::neural::transformer_layer_block_backward(
            forward.cache, parameters, upstream);
    const auto evaluate = [&]() {
        return objective(inputs, parameters, upstream);
    };

    // The full composed layer must propagate the output gradient through both
    // residual blocks and every attention/FFN trainable parameter.
    check_matrix_gradient(inputs, gradients.input_gradients, evaluate);

    check_vector_gradient(attention.norm_scale,
                          gradients.attention.norm_scale_gradients, evaluate);
    check_matrix_gradient(attention.query_weights,
                          gradients.attention.query_weight_gradients, evaluate);
    check_vector_gradient(attention.query_bias,
                          gradients.attention.query_bias_gradients, evaluate);
    check_matrix_gradient(attention.key_weights,
                          gradients.attention.key_weight_gradients, evaluate);
    check_vector_gradient(attention.key_bias,
                          gradients.attention.key_bias_gradients, evaluate);
    check_matrix_gradient(attention.value_weights,
                          gradients.attention.value_weight_gradients, evaluate);
    check_vector_gradient(attention.value_bias,
                          gradients.attention.value_bias_gradients, evaluate);
    check_matrix_gradient(attention.output_weights,
                          gradients.attention.output_weight_gradients, evaluate);
    check_vector_gradient(attention.output_bias,
                          gradients.attention.output_bias_gradients, evaluate);

    check_vector_gradient(feed_forward.norm_scale,
                          gradients.feed_forward.norm_scale_gradients, evaluate);
    check_matrix_gradient(feed_forward.gate_weights,
                          gradients.feed_forward.gate_weight_gradients, evaluate);
    check_vector_gradient(feed_forward.gate_bias,
                          gradients.feed_forward.gate_bias_gradients, evaluate);
    check_matrix_gradient(feed_forward.up_weights,
                          gradients.feed_forward.up_weight_gradients, evaluate);
    check_vector_gradient(feed_forward.up_bias,
                          gradients.feed_forward.up_bias_gradients, evaluate);
    check_matrix_gradient(feed_forward.down_weights,
                          gradients.feed_forward.down_weight_gradients, evaluate);
    check_vector_gradient(feed_forward.down_bias,
                          gradients.feed_forward.down_bias_gradients, evaluate);

    return 0;
}
