#include "queen/core/engine.hpp"

namespace queen::core {

Engine::Engine(neural::ModelConfig config) : model_(config) {}

const neural::Model& Engine::model() const noexcept {
    return model_;
}

const tokenizer::ByteTokenizer& Engine::tokenizer() const noexcept {
    return tokenizer_;
}

} // namespace queen::core
