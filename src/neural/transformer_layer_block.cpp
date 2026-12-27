#include "queen/neural/transformer_layer_block.hpp"

#include <utility>

namespace queen::neural {

TransformerLayerBlockForwardResult transformer_layer_block_forward(
    const AttentionBlockMatrix& inputs,
    const TransformerLayerBlockParameters& parameters) {
    auto attention =
        attention_block_forward(inputs, parameters.attention);
    auto feed_forward =
        feed_forward_block_forward(attention.outputs, parameters.feed_forward);

    TransformerLayerBlockForwardResult result;
    result.outputs = std::move(feed_forward.outputs);
    result.cache.attention = std::move(attention.cache);
    result.cache.feed_forward = std::move(feed_forward.cache);
    return result;
}

TransformerLayerBlockGradients transformer_layer_block_backward(
    const TransformerLayerBlockCache& cache,
    const TransformerLayerBlockParameters& parameters,
    const AttentionBlockMatrix& output_gradients) {
    // Reverse the forward order: the FFN receives the layer output gradient,
    // and its input gradient becomes the attention block's upstream gradient.
    auto feed_forward_gradients =
        feed_forward_block_backward(cache.feed_forward,
                                    parameters.feed_forward,
                                    output_gradients);
    auto attention_gradients =
        attention_block_backward(cache.attention,
                                 parameters.attention,
                                 feed_forward_gradients.input_gradients);

    TransformerLayerBlockGradients result;
    result.input_gradients = std::move(attention_gradients.input_gradients);
    result.attention = std::move(attention_gradients);
    result.feed_forward = std::move(feed_forward_gradients);
    return result;
}

} // namespace queen::neural
