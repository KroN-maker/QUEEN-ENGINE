#include "queen/core/engine.hpp"

namespace queen::core {

Engine::Engine(neural::ModelConfig config) : model_(config) {}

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

} // namespace queen::core
