#include "queen/neural/tied_projection.hpp"

#include <stdexcept>

namespace queen::neural {

TiedProjectionGradients tied_output_projection_backward(
    const LogitMatrix& hidden,
    const LogitMatrix& token_embeddings,
    const LogitMatrix& logit_gradients) {
    if (hidden.empty() || token_embeddings.empty() ||
        hidden.size() != logit_gradients.size()) {
        throw std::invalid_argument("QUEEN tied projection requires matching non-empty inputs");
    }
    const std::size_t width = hidden.front().size();
    if (width == 0) {
        throw std::invalid_argument("QUEEN tied projection requires non-empty vectors");
    }
    for (const auto& row : hidden)
        if (row.size() != width)
            throw std::invalid_argument("QUEEN hidden rows must have equal width");
    for (const auto& row : token_embeddings)
        if (row.size() != width)
            throw std::invalid_argument("QUEEN embedding rows must match hidden width");
    for (const auto& row : logit_gradients)
        if (row.size() != token_embeddings.size())
            throw std::invalid_argument("QUEEN logit gradient width must match vocabulary");

    TiedProjectionGradients result;
    result.hidden_gradients.assign(hidden.size(), std::vector<float>(width, 0.0F));
    result.embedding_gradients.assign(token_embeddings.size(), std::vector<float>(width, 0.0F));

    for (std::size_t position = 0; position < hidden.size(); ++position) {
        for (std::size_t token = 0; token < token_embeddings.size(); ++token) {
            const float gradient = logit_gradients[position][token];
            for (std::size_t channel = 0; channel < width; ++channel) {
                result.hidden_gradients[position][channel] +=
                    gradient * token_embeddings[token][channel];
                result.embedding_gradients[token][channel] +=
                    gradient * hidden[position][channel];
            }
        }
    }
    return result;
}

} // namespace queen::neural
