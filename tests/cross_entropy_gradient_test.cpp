#include "queen/neural/cross_entropy.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

int main() {
    queen::neural::LogitMatrix logits{
        {0.2F, -0.4F, 1.1F},
        {-0.7F, 0.3F, 0.1F},
    };
    const std::vector<std::uint32_t> targets{2, 0};
    const auto result = queen::neural::causal_cross_entropy(logits, targets);

    assert(std::isfinite(result.mean_loss));
    assert(result.logit_gradients.size() == logits.size());

    constexpr float epsilon = 1.0e-3F;
    constexpr float tolerance = 2.0e-3F;
    for (std::size_t row = 0; row < logits.size(); ++row) {
        for (std::size_t column = 0; column < logits[row].size(); ++column) {
            auto plus = logits;
            auto minus = logits;
            plus[row][column] += epsilon;
            minus[row][column] -= epsilon;
            const float loss_plus =
                queen::neural::causal_cross_entropy(plus, targets).mean_loss;
            const float loss_minus =
                queen::neural::causal_cross_entropy(minus, targets).mean_loss;
            const float numerical =
                (loss_plus - loss_minus) / (2.0F * epsilon);
            const float analytical = result.logit_gradients[row][column];
            assert(std::fabs(numerical - analytical) < tolerance);
        }
    }

    bool rejected_empty = false;
    try {
        (void)queen::neural::causal_cross_entropy({}, {});
    } catch (const std::invalid_argument&) {
        rejected_empty = true;
    }
    assert(rejected_empty);

    bool rejected_target = false;
    try {
        (void)queen::neural::causal_cross_entropy({{0.0F, 1.0F}}, {2});
    } catch (const std::out_of_range&) {
        rejected_target = true;
    }
    assert(rejected_target);
    return 0;
}
