#include "queen/neural/model.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

int main() {
    queen::neural::Model model({8, 8, 4, 1, 2, 424242});
    const std::vector<std::uint32_t> inputs{1, 2, 3, 4, 5};
    const std::vector<std::uint32_t> targets{2, 3, 4, 5, 6};

    const float initial_loss = model.evaluate_loss(inputs, targets);
    assert(std::isfinite(initial_loss));
    assert(model.training_steps() == 0);

    const auto initial_logits = model.forward(inputs);
    bool saw_nonzero_gradient = false;
    for (int step = 0; step < 100; ++step) {
        const auto result = model.train_step(inputs, targets, 0.05F);
        assert(std::isfinite(result.loss));
        assert(std::isfinite(result.gradient_l2_norm));
        assert(result.gradient_l2_norm > 0.0F);
        assert(result.training_step == static_cast<std::uint64_t>(step + 1));
        saw_nonzero_gradient = saw_nonzero_gradient || result.gradient_l2_norm > 0.0F;
    }

    const float final_loss = model.evaluate_loss(inputs, targets);
    assert(model.training_steps() == 100);
    assert(saw_nonzero_gradient);
    assert(final_loss < initial_loss);

    const auto trained_logits = model.forward(inputs);
    assert(trained_logits != initial_logits);

    bool rejected_bad_learning_rate = false;
    try {
        (void)model.train_step(inputs, targets, 0.0F);
    } catch (const std::invalid_argument&) {
        rejected_bad_learning_rate = true;
    }
    assert(rejected_bad_learning_rate);

    bool rejected_mismatched_targets = false;
    try {
        (void)model.train_step(inputs, {1, 2}, 0.01F);
    } catch (const std::invalid_argument&) {
        rejected_mismatched_targets = true;
    }
    assert(rejected_mismatched_targets);
    assert(model.training_steps() == 100);
    return 0;
}
