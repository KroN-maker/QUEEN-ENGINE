#include "queen/core/engine.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace queen::core {

Engine::Engine(neural::ModelConfig config)
    : model_(config), feedback_model_(config.vocabulary_size) {}

const neural::Model& Engine::model() const noexcept {
    return model_;
}

const tokenizer::ByteTokenizer& Engine::tokenizer() const noexcept {
    return tokenizer_;
}

learning::FeedbackMemory& Engine::feedback_memory() noexcept {
    return feedback_memory_;
}

const learning::FeedbackMemory& Engine::feedback_memory() const noexcept {
    return feedback_memory_;
}

const neural::BigramLanguageModel& Engine::feedback_model() const noexcept {
    return feedback_model_;
}

std::vector<float> Engine::train_from_feedback(
    std::size_t epochs, float learning_rate) {
    const auto& examples = feedback_memory_.corrections();
    if (examples.empty()) return {};

    std::vector<double> total_losses(epochs, 0.0);
    std::size_t trained_examples = 0;
    for (const auto& example : examples) {
        const auto bytes = tokenizer_.encode(
            example.question + "\n" + example.corrected_answer);
        std::vector<std::uint32_t> tokens;
        tokens.reserve(bytes.size());
        for (const auto token : bytes) tokens.push_back(token);
        if (tokens.size() < 2U) continue;

        const auto losses = feedback_model_.train(tokens, epochs, learning_rate);
        for (std::size_t epoch = 0; epoch < losses.size(); ++epoch) {
            total_losses[epoch] += losses[epoch];
        }
        ++trained_examples;
    }

    if (trained_examples == 0U) return {};
    std::vector<float> mean_losses;
    mean_losses.reserve(epochs);
    for (const double loss : total_losses) {
        mean_losses.push_back(static_cast<float>(
            loss / static_cast<double>(trained_examples)));
    }
    return mean_losses;
}

} // namespace queen::core
