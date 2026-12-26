#include "queen/neural/cross_entropy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace queen::neural {

CrossEntropyResult causal_cross_entropy(
    const LogitMatrix& logits,
    const std::vector<std::uint32_t>& targets) {
    if (logits.empty() || targets.size() != logits.size()) {
        throw std::invalid_argument("QUEEN cross-entropy requires matching non-empty sequences");
    }

    const std::size_t vocabulary_size = logits.front().size();
    if (vocabulary_size < 2) {
        throw std::invalid_argument("QUEEN cross-entropy requires at least two classes");
    }

    CrossEntropyResult result;
    result.logit_gradients.resize(logits.size());
    double total_loss = 0.0;
    const float sequence_scale = 1.0F / static_cast<float>(logits.size());

    for (std::size_t position = 0; position < logits.size(); ++position) {
        const auto& row = logits[position];
        if (row.size() != vocabulary_size) {
            throw std::invalid_argument("QUEEN cross-entropy rows must have equal width");
        }
        if (targets[position] >= vocabulary_size) {
            throw std::out_of_range("QUEEN cross-entropy target exceeds vocabulary size");
        }

        float maximum = -std::numeric_limits<float>::infinity();
        for (const float value : row) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("QUEEN cross-entropy logits must be finite");
            }
            maximum = std::max(maximum, value);
        }

        double denominator = 0.0;
        for (const float value : row) {
            denominator += std::exp(static_cast<double>(value - maximum));
        }
        const double log_partition =
            static_cast<double>(maximum) + std::log(denominator);
        total_loss += log_partition - row[targets[position]];

        auto& gradient = result.logit_gradients[position];
        gradient.resize(vocabulary_size);
        for (std::size_t token = 0; token < vocabulary_size; ++token) {
            const double probability =
                std::exp(static_cast<double>(row[token] - maximum)) / denominator;
            const double indicator = token == targets[position] ? 1.0 : 0.0;
            gradient[token] =
                static_cast<float>((probability - indicator) * sequence_scale);
        }
    }

    result.mean_loss = static_cast<float>(total_loss * sequence_scale);
    return result;
}

} // namespace queen::neural
