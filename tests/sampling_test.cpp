#include "queen/neural/sampling.hpp"

#include <cassert>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    using queen::neural::SamplingConfig;
    using queen::neural::sample_next_token;

    // Suffix 2,3,4 has previously been followed by 5: block that continuation.
    {
        std::vector<float> logits(8, -20.0F);
        logits[5] = 20.0F;
        logits[6] = 10.0F;
        const std::vector<std::uint32_t> history{2, 3, 4, 5, 8, 2, 3, 4};
        std::mt19937_64 rng(7);
        assert(sample_next_token(logits, history, rng, SamplingConfig{0.5F, 1, 4}) == 6);
    }

    // Top-k=1 selects the highest finite logit.
    {
        const std::vector<float> logits{0.0F, 2.0F, 7.0F, 1.0F};
        std::mt19937_64 rng(9);
        assert(sample_next_token(logits, {}, rng, SamplingConfig{1.0F, 1, 0}) == 2);
    }

    // Equal seeds produce equal sampling sequences.
    {
        const std::vector<float> logits{0.1F, 0.2F, 0.3F, 0.4F};
        std::mt19937_64 a(1234), b(1234);
        const SamplingConfig config{0.9F, 4, 0};
        for (int i = 0; i < 20; ++i) {
            assert(sample_next_token(logits, {}, a, config) ==
                   sample_next_token(logits, {}, b, config));
        }
    }

    // If every candidate is blocked, relax the constraint for this step.
    {
        const std::vector<float> logits{-std::numeric_limits<float>::infinity(),
                                         -std::numeric_limits<float>::infinity(), 5.0F};
        const std::vector<std::uint32_t> history{2, 5, 2};
        std::mt19937_64 rng(3);
        assert(sample_next_token(logits, history, rng, SamplingConfig{0.8F, 1, 2}) == 2);
    }

    // Invalid settings fail explicitly.
    {
        std::mt19937_64 rng(1);
        bool bad_temperature = false;
        try { (void)sample_next_token({1.0F, 2.0F}, {}, rng, SamplingConfig{0.0F, 2, 0}); }
        catch (const std::invalid_argument&) { bad_temperature = true; }
        assert(bad_temperature);

        bool bad_ngram = false;
        try { (void)sample_next_token({1.0F, 2.0F}, {}, rng, SamplingConfig{0.8F, 2, 1}); }
        catch (const std::invalid_argument&) { bad_ngram = true; }
        assert(bad_ngram);
    }
    return 0;
}
