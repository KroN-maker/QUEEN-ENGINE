#include "queen/neural/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace queen::neural {
namespace {

struct Candidate {
    std::uint32_t token;
    float logit;
};

std::vector<std::uint32_t> blocked_continuations(
    const std::vector<std::uint32_t>& history, std::size_t ngram_size) {
    std::vector<std::uint32_t> blocked;
    if (ngram_size < 2 || history.size() < ngram_size - 1) return blocked;

    const std::size_t prefix_size = ngram_size - 1;
    const auto suffix = history.end() - static_cast<std::ptrdiff_t>(prefix_size);
    for (std::size_t start = 0; start + prefix_size < history.size(); ++start) {
        bool matches = true;
        for (std::size_t offset = 0; offset < prefix_size; ++offset) {
            if (history[start + offset] != *(suffix + static_cast<std::ptrdiff_t>(offset))) {
                matches = false;
                break;
            }
        }
        if (matches) blocked.push_back(history[start + prefix_size]);
    }
    return blocked;
}

} // namespace

std::uint32_t sample_next_token(
    const std::vector<float>& logits,
    const std::vector<std::uint32_t>& history,
    std::mt19937_64& random,
    const SamplingConfig& config) {
    if (logits.empty()) throw std::invalid_argument("QUEEN sampling requires non-empty logits");
    if (!std::isfinite(config.temperature) || config.temperature <= 0.0F) {
        throw std::invalid_argument("QUEEN sampling temperature must be finite and greater than zero");
    }
    if (config.no_repeat_ngram_size == 1) {
        throw std::invalid_argument("QUEEN no_repeat_ngram_size must be 0 or at least 2");
    }
    if (logits.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("QUEEN sampling vocabulary is too large");
    }

    const auto blocked = blocked_continuations(history, config.no_repeat_ngram_size);
    std::vector<Candidate> candidates;
    candidates.reserve(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        if (!std::isfinite(logits[index])) continue;
        const auto token = static_cast<std::uint32_t>(index);
        if (std::find(blocked.begin(), blocked.end(), token) == blocked.end()) {
            candidates.push_back({token, logits[index]});
        }
    }

    // Relax the n-gram constraint for one step rather than deadlocking generation.
    if (candidates.empty() && !blocked.empty()) {
        for (std::size_t index = 0; index < logits.size(); ++index) {
            if (std::isfinite(logits[index])) {
                candidates.push_back({static_cast<std::uint32_t>(index), logits[index]});
            }
        }
    }
    if (candidates.empty()) throw std::runtime_error("QUEEN sampling found no finite logits");

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.logit > b.logit; });
    if (config.top_k > 0 && candidates.size() > config.top_k) {
        candidates.resize(config.top_k);
    }

    const float max_logit = candidates.front().logit;
    std::vector<double> weights;
    weights.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        const double scaled = (static_cast<double>(candidate.logit) - max_logit) /
                              static_cast<double>(config.temperature);
        weights.push_back(std::exp(scaled));
    }

    std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
    return candidates[distribution(random)].token;
}

} // namespace queen::neural
