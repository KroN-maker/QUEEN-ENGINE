#pragma once

#include "queen/neural/cross_entropy.hpp"

namespace queen::neural {

struct TiedProjectionGradients {
    LogitMatrix hidden_gradients;
    LogitMatrix embedding_gradients;
};

// Backpropagates logit gradients through logits = hidden * embedding^T.
// Because the output projection is tied to token embeddings, embedding_gradients
// accumulates contributions from every sequence position.
[[nodiscard]] TiedProjectionGradients
tied_output_projection_backward(const LogitMatrix& hidden,
                                const LogitMatrix& token_embeddings,
                                const LogitMatrix& logit_gradients);

} // namespace queen::neural
