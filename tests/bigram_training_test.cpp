#include "queen/neural/bigram_model.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
    using queen::neural::BigramLanguageModel;
    const std::vector<std::uint32_t> repeating_pattern{
        1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2
    };

    BigramLanguageModel model(8);
    const float initial_loss = model.evaluate_loss(repeating_pattern);
    const auto history = model.train(repeating_pattern, 80, 0.25F);
    const float trained_loss = model.evaluate_loss(repeating_pattern);

    assert(history.size() == 80);
    assert(model.training_steps() == 80U * (repeating_pattern.size() - 1U));
    assert(std::isfinite(initial_loss));
    assert(std::isfinite(trained_loss));
    assert(trained_loss < initial_loss);
    assert(model.predict_next(1) == 2);
    assert(model.predict_next(2) == 1);

    const char* path = "queen_bigram_test.ckpt";
    model.save(path);
    BigramLanguageModel restored(8);
    restored.load(path);
    std::remove(path);
    assert(restored.training_steps() == model.training_steps());
    assert(restored.predict_next(1) == 2);
    assert(std::fabs(restored.evaluate_loss(repeating_pattern) - trained_loss) < 1.0e-6F);

    bool rejected_bad_token = false;
    try {
        (void)model.evaluate_loss({1, 8});
    } catch (const std::out_of_range&) {
        rejected_bad_token = true;
    }
    assert(rejected_bad_token);

    bool rejected_bad_rate = false;
    try {
        (void)model.train(repeating_pattern, 1, 0.0F);
    } catch (const std::invalid_argument&) {
        rejected_bad_rate = true;
    }
    assert(rejected_bad_rate);
    return 0;
}
