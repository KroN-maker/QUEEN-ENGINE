#pragma once

#include "queen/neural/model.hpp"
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

private:
    neural::Model model_;
    tokenizer::ByteTokenizer tokenizer_;
    learning::FeedbackMemory feedback_memory_;
};

} // namespace queen::core
