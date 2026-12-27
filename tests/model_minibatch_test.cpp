#include "queen/neural/model.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {

float weighted_batch_loss(
    const queen::neural::Model& model,
    const std::vector<queen::neural::TrainingExample>& examples) {
    double weighted_loss = 0.0;
    std::uint64_t token_count = 0;
    for (const auto& example : examples) {
        const auto count = static_cast<std::uint64_t>(example.token_ids.size());
        weighted_loss += static_cast<double>(
            model.evaluate_loss(example.token_ids, example.targets)) *
            static_cast<double>(count);
        token_count += count;
    }
    assert(token_count > 0U);
    return static_cast<float>(weighted_loss / static_cast<double>(token_count));
}

} // namespace

int main() {
    using queen::neural::AdamWConfig;
    using queen::neural::Model;
    using queen::neural::ModelConfig;
    using queen::neural::TrainingExample;

    const ModelConfig config{8, 8, 4, 1, 2, 707070};
    const AdamWConfig optimizer{0.9F, 0.999F, 1.0e-8F, 0.005F};
    const std::vector<TrainingExample> batch{
        {{1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}},
        {{2, 3, 4}, {3, 4, 5}},
        {{5, 4, 3, 2}, {4, 3, 2, 1}}
    };

    Model model(config);
    const float initial_loss = weighted_batch_loss(model, batch);
    assert(model.training_steps() == 0U);
    assert(model.optimizer_steps() == 0U);

    for (std::uint64_t step = 1; step <= 120U; ++step) {
        const auto result = model.train_batch_adamw(
            batch, 0.01F, optimizer);
        assert(std::isfinite(result.loss));
        assert(std::isfinite(result.gradient_l2_norm));
        assert(result.gradient_l2_norm > 0.0F);
        assert(result.training_step == step);
        assert(model.optimizer_steps() == step);
    }

    const float final_loss = weighted_batch_loss(model, batch);
    assert(model.training_steps() == 120U);
    assert(model.optimizer_steps() == 120U);
    assert(final_loss < initial_loss);

    const auto directory = std::filesystem::temp_directory_path();
    const auto checkpoint_path = directory / "queen_minibatch_roundtrip.ckpt";
    std::error_code ignored;
    std::filesystem::remove(checkpoint_path, ignored);
    model.save(checkpoint_path);

    Model restored = Model::load(checkpoint_path);
    assert(restored.training_steps() == model.training_steps());
    assert(restored.optimizer_steps() == model.optimizer_steps());
    for (const auto& example : batch) {
        assert(restored.forward(example.token_ids) ==
               model.forward(example.token_ids));
        assert(restored.evaluate_loss(example.token_ids, example.targets) ==
               model.evaluate_loss(example.token_ids, example.targets));
    }

    // After restoring the model and moments, one complete batch update must
    // match an uninterrupted update exactly.
    const auto uninterrupted =
        model.train_batch_adamw(batch, 0.005F, optimizer);
    const auto resumed =
        restored.train_batch_adamw(batch, 0.005F, optimizer);
    assert(uninterrupted.loss == resumed.loss);
    assert(uninterrupted.gradient_l2_norm == resumed.gradient_l2_norm);
    assert(uninterrupted.training_step == resumed.training_step);
    assert(model.optimizer_steps() == restored.optimizer_steps());
    for (const auto& example : batch) {
        assert(restored.forward(example.token_ids) ==
               model.forward(example.token_ids));
    }

    const auto before_invalid = restored.training_steps();
    bool rejected_empty_batch = false;
    try {
        (void)restored.train_batch_adamw({}, 0.005F, optimizer);
    } catch (const std::invalid_argument&) {
        rejected_empty_batch = true;
    }
    assert(rejected_empty_batch);

    bool rejected_bad_example = false;
    try {
        (void)restored.train_batch_adamw(
            {{{1, 2, 3}, {2, 3}}}, 0.005F, optimizer);
    } catch (const std::invalid_argument&) {
        rejected_bad_example = true;
    }
    assert(rejected_bad_example);
    assert(restored.training_steps() == before_invalid);
    assert(restored.optimizer_steps() == before_invalid);

    std::filesystem::remove(checkpoint_path, ignored);
    return 0;
}
