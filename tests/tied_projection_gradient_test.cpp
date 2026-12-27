#include "queen/neural/tied_projection.hpp"

#include <cassert>
#include <cmath>

namespace {
queen::neural::LogitMatrix make_logits(
    const queen::neural::LogitMatrix& hidden,
    const queen::neural::LogitMatrix& embeddings) {
    queen::neural::LogitMatrix logits(hidden.size(),
        std::vector<float>(embeddings.size(), 0.0F));
    for (std::size_t p = 0; p < hidden.size(); ++p)
        for (std::size_t t = 0; t < embeddings.size(); ++t)
            for (std::size_t d = 0; d < hidden[p].size(); ++d)
                logits[p][t] += hidden[p][d] * embeddings[t][d];
    return logits;
}
float objective(const queen::neural::LogitMatrix& hidden,
                const queen::neural::LogitMatrix& embeddings,
                const std::vector<std::uint32_t>& targets) {
    return queen::neural::causal_cross_entropy(make_logits(hidden, embeddings), targets).mean_loss;
}
}

int main() {
    queen::neural::LogitMatrix hidden{{0.2F, -0.3F}, {0.7F, 0.1F}};
    queen::neural::LogitMatrix embeddings{{0.4F, 0.2F}, {-0.5F, 0.8F}, {0.1F, -0.6F}};
    const std::vector<std::uint32_t> targets{1, 2};
    const auto loss = queen::neural::causal_cross_entropy(make_logits(hidden, embeddings), targets);
    const auto gradients = queen::neural::tied_output_projection_backward(
        hidden, embeddings, loss.logit_gradients);

    constexpr float epsilon = 1.0e-3F;
    constexpr float tolerance = 2.5e-3F;
    for (std::size_t p = 0; p < hidden.size(); ++p) {
        for (std::size_t d = 0; d < hidden[p].size(); ++d) {
            auto plus = hidden, minus = hidden;
            plus[p][d] += epsilon; minus[p][d] -= epsilon;
            const float numeric = (objective(plus, embeddings, targets) -
                                   objective(minus, embeddings, targets)) / (2.0F * epsilon);
            assert(std::fabs(numeric - gradients.hidden_gradients[p][d]) < tolerance);
        }
    }
    for (std::size_t t = 0; t < embeddings.size(); ++t) {
        for (std::size_t d = 0; d < embeddings[t].size(); ++d) {
            auto plus = embeddings, minus = embeddings;
            plus[t][d] += epsilon; minus[t][d] -= epsilon;
            const float numeric = (objective(hidden, plus, targets) -
                                   objective(hidden, minus, targets)) / (2.0F * epsilon);
            assert(std::fabs(numeric - gradients.embedding_gradients[t][d]) < tolerance);
        }
    }
    return 0;
}
