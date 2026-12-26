#pragma once

#include <cstdint>
#include <memory>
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

// Decoder-only Transformer initialized from a reproducible random seed.
// It is an untrained research model until optimized on a training corpus.
class Model final {
public:
    explicit Model(ModelConfig config);
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;

    [[nodiscard]] const ModelConfig& config() const noexcept;

    // Returns one vocabulary-logit vector per input token.
    // Causal masking ensures position i cannot attend to positions > i.
    [[nodiscard]] std::vector<std::vector<float>>
    forward(const std::vector<std::uint32_t>& token_ids) const;

private:
    struct Impl;
    ModelConfig config_;
    std::unique_ptr<Impl> impl_;
};

} // namespace queen::neural
