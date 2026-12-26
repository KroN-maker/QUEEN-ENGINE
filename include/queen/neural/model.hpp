#pragma once

#include <cstdint>
#include <vector>

namespace queen::neural {

struct ModelConfig {
    std::uint32_t vocabulary_size = 256;
    std::uint32_t context_length = 128;
    std::uint32_t embedding_dim = 64;
    std::uint32_t layer_count = 2;
    std::uint32_t attention_head_count = 4;
    std::uint64_t initialization_seed = 1;
};

// Original QUEEN model API. The first implementation milestone deliberately
// exposes configuration and validation before claiming trained generation.
class Model final {
public:
    explicit Model(ModelConfig config);
    [[nodiscard]] const ModelConfig& config() const noexcept;

private:
    ModelConfig config_;
};

} // namespace queen::neural
