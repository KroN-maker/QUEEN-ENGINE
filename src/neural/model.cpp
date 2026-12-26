#include "queen/neural/model.hpp"

#include <stdexcept>

namespace queen::neural {

Model::Model(ModelConfig config) : config_(config) {
    if (config_.vocabulary_size < 2 || config_.context_length == 0 ||
        config_.embedding_dim == 0 || config_.layer_count == 0 ||
        config_.attention_head_count == 0) {
        throw std::invalid_argument("QUEEN model dimensions must be positive");
    }
    if (config_.embedding_dim % config_.attention_head_count != 0) {
        throw std::invalid_argument("embedding_dim must be divisible by attention_head_count");
    }
}

const ModelConfig& Model::config() const noexcept {
    return config_;
}

} // namespace queen::neural
