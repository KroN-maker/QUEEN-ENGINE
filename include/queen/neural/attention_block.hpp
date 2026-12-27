#pragma once

#include <cstddef>
#include <vector>

namespace queen::neural {

using AttentionBlockMatrix = std::vector<std::vector<float>>;

// Parameters for a pre-norm causal multi-head self-attention residual block.
// All four projections use weights shaped [width, width] and a width-sized bias.
struct AttentionBlockParameters {
    std::size_t attention_head_count = 1;
    std::vector<float> norm_scale;
    AttentionBlockMatrix query_weights;
    std::vector<float> query_bias;
    AttentionBlockMatrix key_weights;
    std::vector<float> key_bias;
    AttentionBlockMatrix value_weights;
    std::vector<float> value_bias;
    AttentionBlockMatrix output_weights;
    std::vector<float> output_bias;
    float norm_epsilon = 1.0e-5F;
};

// Explicit forward-pass values required to differentiate attention.
struct AttentionBlockCache {
    AttentionBlockMatrix residual_inputs;
    AttentionBlockMatrix normalized_inputs;
    AttentionBlockMatrix query;
    AttentionBlockMatrix key;
    AttentionBlockMatrix value;
    // One [sequence, sequence] probability matrix per head. Future positions
    // are exactly zero because the forward pass applies a causal mask.
    std::vector<AttentionBlockMatrix> attention_probabilities;
    AttentionBlockMatrix attended;
    AttentionBlockMatrix branch_outputs;
};

struct AttentionBlockForwardResult {
    AttentionBlockMatrix outputs;
    AttentionBlockCache cache;
};

struct AttentionBlockGradients {
    AttentionBlockMatrix input_gradients;
    std::vector<float> norm_scale_gradients;
    AttentionBlockMatrix query_weight_gradients;
    std::vector<float> query_bias_gradients;
    AttentionBlockMatrix key_weight_gradients;
    std::vector<float> key_bias_gradients;
    AttentionBlockMatrix value_weight_gradients;
    std::vector<float> value_bias_gradients;
    AttentionBlockMatrix output_weight_gradients;
    std::vector<float> output_bias_gradients;
};

// Forward pass: input + output_projection(causal_multi_head_attention(Q,K,V)),
// where Q/K/V are projected from RMSNorm(input).
[[nodiscard]] AttentionBlockForwardResult attention_block_forward(
    const AttentionBlockMatrix& inputs,
    const AttentionBlockParameters& parameters);

// Backpropagates through the residual, output projection, causal attention
// softmax, Q/K/V projections, and RMSNorm. The cache must belong to the same
// inputs and parameters used by the forward pass.
[[nodiscard]] AttentionBlockGradients attention_block_backward(
    const AttentionBlockCache& cache,
    const AttentionBlockParameters& parameters,
    const AttentionBlockMatrix& output_gradients);

} // namespace queen::neural
