#pragma once

#include <vector>

namespace queen::neural {

using FeedForwardMatrix = std::vector<std::vector<float>>;

// Parameters for a pre-norm SwiGLU feed-forward residual block:
// output = input + down(SiLU(gate(RMSNorm(input))) * up(RMSNorm(input))).
struct FeedForwardBlockParameters {
    std::vector<float> norm_scale;
    FeedForwardMatrix gate_weights;
    std::vector<float> gate_bias;
    FeedForwardMatrix up_weights;
    std::vector<float> up_bias;
    FeedForwardMatrix down_weights;
    std::vector<float> down_bias;
    float norm_epsilon = 1.0e-5F;
};

// Values retained from the forward pass and required by backward propagation.
struct FeedForwardBlockCache {
    FeedForwardMatrix residual_inputs;
    FeedForwardMatrix normalized_inputs;
    FeedForwardMatrix gate_pre_activations;
    FeedForwardMatrix up_pre_activations;
    FeedForwardMatrix swiglu_outputs;
    FeedForwardMatrix branch_outputs;
};

struct FeedForwardBlockForwardResult {
    FeedForwardMatrix outputs;
    FeedForwardBlockCache cache;
};

struct FeedForwardBlockGradients {
    FeedForwardMatrix input_gradients;
    std::vector<float> norm_scale_gradients;
    FeedForwardMatrix gate_weight_gradients;
    std::vector<float> gate_bias_gradients;
    FeedForwardMatrix up_weight_gradients;
    std::vector<float> up_bias_gradients;
    FeedForwardMatrix down_weight_gradients;
    std::vector<float> down_bias_gradients;
};

// Forward pass for a pre-norm SwiGLU feed-forward residual block.
[[nodiscard]] FeedForwardBlockForwardResult feed_forward_block_forward(
    const FeedForwardMatrix& inputs,
    const FeedForwardBlockParameters& parameters);

// Composes residual, Linear, SwiGLU, and RMSNorm backward operations.
// The cache must have been produced for the same inputs and parameters.
[[nodiscard]] FeedForwardBlockGradients feed_forward_block_backward(
    const FeedForwardBlockCache& cache,
    const FeedForwardBlockParameters& parameters,
    const FeedForwardMatrix& output_gradients);

} // namespace queen::neural
