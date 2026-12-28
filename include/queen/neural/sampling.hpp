#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace queen::neural {

// Sampling changes how trained logits are decoded; it does not change weights.
struct SamplingConfig {
    float temperature = 0.8F;
    std::size_t top_k = 24;
    std::size_t no_repeat_ngram_size = 5;
};

// history contains the prompt and all tokens generated so far.
[[nodiscard]] std::uint32_t sample_next_token(
    const std::vector<float>& logits,
    const std::vector<std::uint32_t>& history,
    std::mt19937_64& random,
    const SamplingConfig& config = {});

} // namespace queen::neural
