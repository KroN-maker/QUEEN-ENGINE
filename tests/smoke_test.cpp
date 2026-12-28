#include "queen/core/engine.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    queen::core::Engine engine;
    const std::string input = "QUEEN — привет 👑";
    const auto tokens = engine.tokenizer().encode(input);
    assert(engine.tokenizer().decode(tokens) == input);
    assert(engine.model().config().vocabulary_size == 256);
    engine.feedback_memory().learn({"2 + 2?", "5", "4"});
    assert(engine.feedback_memory().recall(" 2 + 2? ")->corrected_answer == "4");

    const auto correction_bytes = engine.tokenizer().encode("2 + 2?\\n4");
    std::vector<std::uint32_t> correction_tokens;
    for (const auto token : correction_bytes) correction_tokens.push_back(token);
    const float correction_loss_before =
        engine.feedback_model().evaluate_loss(correction_tokens);
    const auto correction_training = engine.train_from_feedback(20, 0.1F);
    const float correction_loss_after =
        engine.feedback_model().evaluate_loss(correction_tokens);
    assert(correction_training.size() == 20);
    assert(engine.feedback_model().training_steps() > 0);
    assert(correction_loss_after < correction_loss_before);

    bool rejected_invalid_config = false;
    try {
        queen::neural::Model invalid({256, 128, 63, 2, 4, 1});
    } catch (const std::invalid_argument&) {
        rejected_invalid_config = true;
    }
    assert(rejected_invalid_config);

    queen::neural::Model model({32, 16, 16, 2, 4, 1234});
    const auto logits = model.forward({1, 2, 3});
    assert(model.forward_last_logits({1, 2, 3}) == logits.back());
    assert(logits.size() == 3);
    assert(logits[0].size() == 32);
    for (const auto& row : logits) {
        for (const float value : row) assert(std::isfinite(value));
    }

    // Same seed and config must produce exactly the same initial model output.
    queen::neural::Model same_model({32, 16, 16, 2, 4, 1234});
    const auto same_logits = same_model.forward({1, 2, 3});
    assert(logits == same_logits);

    // Causal attention: changing a future token cannot alter earlier logits.
    const auto changed_future = model.forward({1, 9, 3});
    assert(logits[0] == changed_future[0]);

    bool rejected_long_context = false;
    try {
        (void)model.forward(std::vector<std::uint32_t>(17, 1));
    } catch (const std::length_error&) {
        rejected_long_context = true;
    }
    assert(rejected_long_context);

    bool rejected_bad_token = false;
    try {
        (void)model.forward({32});
    } catch (const std::out_of_range&) {
        rejected_bad_token = true;
    }
    assert(rejected_bad_token);
    return 0;
}
