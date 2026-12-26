#pragma once

#include <cstdint>
#include <vector>

namespace queen::neural {

using LogitMatrix = std::vector<std::vector<float>>;

struct CrossEntropyResult {
    float mean_loss = 0.0F;
    // Derivative of mean_loss with respect to each input logit.
    LogitMatrix logit_gradients;
};

// Computes mean next-token cross-entropy over a sequence. Row i contains
// logits for predicting targets[i]. The returned gradient is analytical
// with respect to logits; it is not yet a gradient for Transformer weights.
[[nodiscard]] CrossEntropyResult
causal_cross_entropy(const LogitMatrix& logits,
                     const std::vector<std::uint32_t>& targets);

} // namespace queen::neural
