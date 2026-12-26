#include "queen/neural/bigram_model.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace queen::neural {

BigramLanguageModel::BigramLanguageModel(std::uint32_t vocabulary_size)
    : vocabulary_size_(vocabulary_size),
      logits_(static_cast<std::size_t>(vocabulary_size) * vocabulary_size, 0.0F) {
    if (vocabulary_size_ < 2U || vocabulary_size_ > 65536U) {
        throw std::invalid_argument("QUEEN bigram vocabulary must be between 2 and 65536");
    }
}

std::uint32_t BigramLanguageModel::vocabulary_size() const noexcept {
    return vocabulary_size_;
}

std::uint64_t BigramLanguageModel::training_steps() const noexcept {
    return training_steps_;
}

void BigramLanguageModel::validate_tokens(
    const std::vector<std::uint32_t>& token_ids) const {
    if (token_ids.size() < 2U) {
        throw std::invalid_argument("QUEEN training sequence needs at least two tokens");
    }
    for (const auto token : token_ids) {
        if (token >= vocabulary_size_) {
            throw std::out_of_range("QUEEN bigram token exceeds vocabulary");
        }
    }
}

float BigramLanguageModel::evaluate_loss(
    const std::vector<std::uint32_t>& token_ids) const {
    validate_tokens(token_ids);
    double total_loss = 0.0;
    for (std::size_t i = 0; i + 1U < token_ids.size(); ++i) {
        const auto previous = token_ids[i];
        const auto target = token_ids[i + 1U];
        const std::size_t offset =
            static_cast<std::size_t>(previous) * vocabulary_size_;

        float maximum = -std::numeric_limits<float>::infinity();
        for (std::uint32_t j = 0; j < vocabulary_size_; ++j) {
            maximum = std::max(maximum, logits_[offset + j]);
        }
        double denominator = 0.0;
        for (std::uint32_t j = 0; j < vocabulary_size_; ++j) {
            denominator += std::exp(static_cast<double>(logits_[offset + j] - maximum));
        }
        const double target_logit =
            static_cast<double>(logits_[offset + target] - maximum);
        total_loss += std::log(denominator) - target_logit;
    }
    return static_cast<float>(total_loss /
                              static_cast<double>(token_ids.size() - 1U));
}

std::vector<float> BigramLanguageModel::train(
    const std::vector<std::uint32_t>& token_ids,
    std::size_t epochs,
    float learning_rate) {
    validate_tokens(token_ids);
    if (epochs == 0U) {
        throw std::invalid_argument("QUEEN training epochs must be positive");
    }
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0F ||
        learning_rate > 10.0F) {
        throw std::invalid_argument("QUEEN learning rate must be in (0, 10]");
    }

    std::vector<float> epoch_losses;
    epoch_losses.reserve(epochs);
    std::vector<float> probabilities(vocabulary_size_);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0;
        for (std::size_t i = 0; i + 1U < token_ids.size(); ++i) {
            const auto previous = token_ids[i];
            const auto target = token_ids[i + 1U];
            const std::size_t offset =
                static_cast<std::size_t>(previous) * vocabulary_size_;

            float maximum = -std::numeric_limits<float>::infinity();
            for (std::uint32_t j = 0; j < vocabulary_size_; ++j) {
                maximum = std::max(maximum, logits_[offset + j]);
            }

            double denominator = 0.0;
            for (std::uint32_t j = 0; j < vocabulary_size_; ++j) {
                probabilities[j] = std::exp(logits_[offset + j] - maximum);
                denominator += probabilities[j];
            }
            for (float& probability : probabilities) {
                probability = static_cast<float>(probability / denominator);
            }

            total_loss += -std::log(std::max(
                static_cast<double>(probabilities[target]),
                std::numeric_limits<double>::min()));

            // Exact softmax-cross-entropy gradient for this training pair.
            for (std::uint32_t j = 0; j < vocabulary_size_; ++j) {
                const float target_value = (j == target) ? 1.0F : 0.0F;
                logits_[offset + j] -= learning_rate *
                                       (probabilities[j] - target_value);
            }
            ++training_steps_;
        }
        epoch_losses.push_back(static_cast<float>(
            total_loss / static_cast<double>(token_ids.size() - 1U)));
    }
    return epoch_losses;
}

std::uint32_t BigramLanguageModel::predict_next(
    std::uint32_t previous_token) const {
    if (previous_token >= vocabulary_size_) {
        throw std::out_of_range("QUEEN bigram input token exceeds vocabulary");
    }
    const std::size_t offset =
        static_cast<std::size_t>(previous_token) * vocabulary_size_;
    std::uint32_t best = 0;
    for (std::uint32_t j = 1; j < vocabulary_size_; ++j) {
        if (logits_[offset + j] > logits_[offset + best]) best = j;
    }
    return best;
}

void BigramLanguageModel::save(const std::string& path) const {
    std::ofstream output(path, std::ios::trunc);
    if (!output) throw std::runtime_error("QUEEN cannot open bigram checkpoint for writing");
    output << "QUEEN_BIGRAM_V1\n" << vocabulary_size_ << '\n'
           << training_steps_ << '\n' << std::setprecision(
                  std::numeric_limits<float>::max_digits10);
    for (const float value : logits_) output << value << '\n';
    if (!output) throw std::runtime_error("QUEEN failed writing bigram checkpoint");
}

void BigramLanguageModel::load(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("QUEEN cannot open bigram checkpoint for reading");
    std::string header;
    std::uint32_t vocabulary = 0;
    std::uint64_t steps = 0;
    if (!std::getline(input, header) || header != "QUEEN_BIGRAM_V1" ||
        !(input >> vocabulary >> steps) || vocabulary != vocabulary_size_) {
        throw std::runtime_error("QUEEN bigram checkpoint header or vocabulary mismatch");
    }

    std::vector<float> loaded(logits_.size());
    for (float& value : loaded) {
        if (!(input >> value) || !std::isfinite(value)) {
            throw std::runtime_error("QUEEN bigram checkpoint contains invalid weights");
        }
    }
    std::string extra;
    if (input >> extra) {
        throw std::runtime_error("QUEEN bigram checkpoint contains trailing data");
    }
    logits_ = std::move(loaded);
    training_steps_ = steps;
}

} // namespace queen::neural
