#pragma once

#include "queen/neural/model.hpp"
#include "queen/neural/bigram_model.hpp"
#include "queen/learning/feedback_memory.hpp"
#include "queen/tokenizer/byte_tokenizer.hpp"

namespace queen::core {

// Portable engine facade. Generation will be enabled only after the neural
// forward pass, sampler, and trained checkpoint format are implemented.
class Engine final {
public:
    explicit Engine(neural::ModelConfig config = {});
    [[nodiscard]] const neural::Model& model() const noexcept;
    [[nodiscard]] const tokenizer::ByteTokenizer& tokenizer() const noexcept;
    [[nodiscard]] learning::FeedbackMemory& feedback_memory() noexcept;
    [[nodiscard]] const learning::FeedbackMemory& feedback_memory() const noexcept;
    [[nodiscard]] const neural::BigramLanguageModel& feedback_model() const noexcept;

    // Train the byte-level baseline only on explicitly stored user corrections.
    // Returns mean loss per epoch, averaged over correction examples.
    [[nodiscard]] std::vector<float> train_from_feedback(
        std::size_t epochs, float learning_rate);

private:
    neural::Model model_;
    tokenizer::ByteTokenizer tokenizer_;
    learning::FeedbackMemory feedback_memory_;
    neural::BigramLanguageModel feedback_model_;
};

} // namespace queen::core
