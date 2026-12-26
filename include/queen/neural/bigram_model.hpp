#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace queen::neural {

// A deliberately small trainable byte-level baseline.
// It learns P(next_byte | previous_byte) from random initialization.
// This is a real trainable model, but it is NOT the Transformer.
class BigramLanguageModel final {
public:
    explicit BigramLanguageModel(std::uint32_t vocabulary_size = 256);

    [[nodiscard]] std::uint32_t vocabulary_size() const noexcept;
    [[nodiscard]] std::uint64_t training_steps() const noexcept;

    // Mean next-token cross-entropy, measured before any parameter updates.
    [[nodiscard]] float evaluate_loss(
        const std::vector<std::uint32_t>& token_ids) const;

    // Online SGD over adjacent token pairs. Returns mean loss per epoch.
    [[nodiscard]] std::vector<float> train(
        const std::vector<std::uint32_t>& token_ids,
        std::size_t epochs,
        float learning_rate);

    // Returns the most likely next token for a given previous token.
    [[nodiscard]] std::uint32_t predict_next(std::uint32_t previous_token) const;

    // Versioned text checkpoint. Loading validates dimensions and finite weights.
    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    std::uint32_t vocabulary_size_;
    std::uint64_t training_steps_ = 0;
    // Row previous-token, column next-token.
    std::vector<float> logits_;
    void validate_tokens(const std::vector<std::uint32_t>& token_ids) const;
};

} // namespace queen::neural
