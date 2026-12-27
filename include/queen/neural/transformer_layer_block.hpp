#pragma once

#include "queen/neural/attention_block.hpp"
#include "queen/neural/feed_forward_block.hpp"

namespace queen::neural {

// One pre-norm decoder Transformer layer:
// attention = input + CausalAttention(RMSNorm(input))
// output = attention + SwiGLUFeedForward(RMSNorm(attention)).
struct TransformerLayerBlockParameters {
    AttentionBlockParameters attention;
    FeedForwardBlockParameters feed_forward;
};

// Both sub-block caches are owned by the layer cache so backward can replay
// the exact forward activations without recomputing or borrowing temporary data.
struct TransformerLayerBlockCache {
    AttentionBlockCache attention;
    FeedForwardBlockCache feed_forward;
};

struct TransformerLayerBlockForwardResult {
    AttentionBlockMatrix outputs;
    TransformerLayerBlockCache cache;
};

struct TransformerLayerBlockGradients {
    AttentionBlockMatrix input_gradients;
    AttentionBlockGradients attention;
    FeedForwardBlockGradients feed_forward;
};

[[nodiscard]] TransformerLayerBlockForwardResult transformer_layer_block_forward(
    const AttentionBlockMatrix& inputs,
    const TransformerLayerBlockParameters& parameters);

// Backpropagates through the FFN first, then routes its input gradient through
// causal attention. The cache must have been produced for the same forward pass.
[[nodiscard]] TransformerLayerBlockGradients transformer_layer_block_backward(
    const TransformerLayerBlockCache& cache,
    const TransformerLayerBlockParameters& parameters,
    const AttentionBlockMatrix& output_gradients);

} // namespace queen::neural
