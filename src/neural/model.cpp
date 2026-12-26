#include "queen/neural/model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace queen::neural {
namespace {

using Matrix = std::vector<std::vector<float>>;

struct Linear {
    std::uint32_t input = 0;
    std::uint32_t output = 0;
    std::vector<float> weight; // [output, input]
    std::vector<float> bias;

    Linear() = default;
    Linear(std::uint32_t in, std::uint32_t out, std::mt19937_64& rng)
        : input(in), output(out), weight(static_cast<std::size_t>(in) * out),
          bias(out, 0.0F) {
        const float scale = std::sqrt(2.0F / static_cast<float>(in + out));
        std::normal_distribution<float> distribution(0.0F, scale);
        for (float& value : weight) value = distribution(rng);
    }

    Matrix apply(const Matrix& values) const {
        Matrix result(values.size(), std::vector<float>(output, 0.0F));
        for (std::size_t row = 0; row < values.size(); ++row) {
            if (values[row].size() != input) {
                throw std::invalid_argument("QUEEN linear input dimension mismatch");
            }
            for (std::uint32_t out = 0; out < output; ++out) {
                float sum = bias[out];
                const std::size_t offset = static_cast<std::size_t>(out) * input;
                for (std::uint32_t in = 0; in < input; ++in) {
                    sum += weight[offset + in] * values[row][in];
                }
                result[row][out] = sum;
            }
        }
        return result;
    }
};

void rms_norm(Matrix& values, const std::vector<float>& scale) {
    constexpr float epsilon = 1.0e-5F;
    for (auto& row : values) {
        float mean_square = 0.0F;
        for (const float value : row) mean_square += value * value;
        mean_square /= static_cast<float>(row.size());
        const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t i = 0; i < row.size(); ++i) {
            row[i] = row[i] * inverse_rms * scale[i];
        }
    }
}

void add_in_place(Matrix& target, const Matrix& residual) {
    if (target.size() != residual.size()) {
        throw std::invalid_argument("QUEEN residual sequence mismatch");
    }
    for (std::size_t row = 0; row < target.size(); ++row) {
        if (target[row].size() != residual[row].size()) {
            throw std::invalid_argument("QUEEN residual width mismatch");
        }
        for (std::size_t col = 0; col < target[row].size(); ++col) {
            target[row][col] += residual[row][col];
        }
    }
}

struct TransformerLayer {
    Linear query;
    Linear key;
    Linear value;
    Linear attention_output;
    Linear gate;
    Linear up;
    Linear down;
    std::vector<float> attention_norm;
    std::vector<float> feed_forward_norm;

    TransformerLayer(std::uint32_t width, std::uint32_t hidden,
                     std::mt19937_64& rng)
        : query(width, width, rng), key(width, width, rng),
          value(width, width, rng), attention_output(width, width, rng),
          gate(width, hidden, rng), up(width, hidden, rng),
          down(hidden, width, rng), attention_norm(width, 1.0F),
          feed_forward_norm(width, 1.0F) {}
};

} // namespace

struct Model::Impl {
    std::vector<std::vector<float>> token_embedding;
    std::vector<std::vector<float>> position_embedding;
    std::vector<TransformerLayer> layers;
    std::vector<float> final_norm;

    explicit Impl(const ModelConfig& config) {
        std::mt19937_64 rng(config.initialization_seed);
        const auto vocab = config.vocabulary_size;
        const auto width = config.embedding_dim;
        const auto hidden = width * 4U;

        std::normal_distribution<float> embedding_distribution(
            0.0F, 1.0F / std::sqrt(static_cast<float>(width)));
        token_embedding.assign(vocab, std::vector<float>(width));
        position_embedding.assign(config.context_length, std::vector<float>(width));
        for (auto& row : token_embedding)
            for (float& value : row) value = embedding_distribution(rng);
        for (auto& row : position_embedding)
            for (float& value : row) value = embedding_distribution(rng);

        layers.reserve(config.layer_count);
        for (std::uint32_t i = 0; i < config.layer_count; ++i)
            layers.emplace_back(width, hidden, rng);
        final_norm.assign(width, 1.0F);
    }
};

Model::Model(ModelConfig config) : config_(config) {
    if (config_.vocabulary_size < 2 || config_.context_length == 0 ||
        config_.embedding_dim == 0 || config_.layer_count == 0 ||
        config_.attention_head_count == 0) {
        throw std::invalid_argument("QUEEN model dimensions must be positive");
    }
    if (config_.embedding_dim % config_.attention_head_count != 0) {
        throw std::invalid_argument("embedding_dim must be divisible by attention_head_count");
    }
    if (config_.embedding_dim > std::numeric_limits<std::uint32_t>::max() / 4U) {
        throw std::invalid_argument("QUEEN embedding dimension is too large");
    }
    impl_ = std::make_unique<Impl>(config_);
}

Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

const ModelConfig& Model::config() const noexcept {
    return config_;
}

std::vector<std::vector<float>>
Model::forward(const std::vector<std::uint32_t>& token_ids) const {
    if (token_ids.empty()) return {};
    if (token_ids.size() > config_.context_length) {
        throw std::length_error("QUEEN input exceeds configured context length");
    }

    const std::uint32_t width = config_.embedding_dim;
    const std::uint32_t heads = config_.attention_head_count;
    const std::uint32_t head_width = width / heads;
    const float attention_scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    const std::size_t sequence = token_ids.size();

    Matrix hidden(sequence, std::vector<float>(width));
    for (std::size_t position = 0; position < sequence; ++position) {
        const auto token = token_ids[position];
        if (token >= config_.vocabulary_size) {
            throw std::out_of_range("QUEEN token ID exceeds vocabulary size");
        }
        for (std::uint32_t channel = 0; channel < width; ++channel) {
            hidden[position][channel] =
                impl_->token_embedding[token][channel] +
                impl_->position_embedding[position][channel];
        }
    }

    for (const auto& layer : impl_->layers) {
        Matrix normalized = hidden;
        rms_norm(normalized, layer.attention_norm);
        const Matrix q = layer.query.apply(normalized);
        const Matrix k = layer.key.apply(normalized);
        const Matrix v = layer.value.apply(normalized);

        Matrix attended(sequence, std::vector<float>(width, 0.0F));
        for (std::uint32_t head = 0; head < heads; ++head) {
            const std::uint32_t offset = head * head_width;
            for (std::size_t query_position = 0; query_position < sequence; ++query_position) {
                std::vector<float> scores(query_position + 1U);
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t key_position = 0; key_position <= query_position; ++key_position) {
                    float score = 0.0F;
                    for (std::uint32_t d = 0; d < head_width; ++d) {
                        score += q[query_position][offset + d] * k[key_position][offset + d];
                    }
                    score *= attention_scale;
                    scores[key_position] = score;
                    maximum = std::max(maximum, score);
                }

                float denominator = 0.0F;
                for (float& score : scores) {
                    score = std::exp(score - maximum);
                    denominator += score;
                }
                for (std::size_t key_position = 0; key_position <= query_position; ++key_position) {
                    const float probability = scores[key_position] / denominator;
                    for (std::uint32_t d = 0; d < head_width; ++d) {
                        attended[query_position][offset + d] +=
                            probability * v[key_position][offset + d];
                    }
                }
            }
        }

        add_in_place(hidden, layer.attention_output.apply(attended));

        normalized = hidden;
        rms_norm(normalized, layer.feed_forward_norm);
        Matrix gate = layer.gate.apply(normalized);
        const Matrix up = layer.up.apply(normalized);
        for (std::size_t row = 0; row < gate.size(); ++row) {
            for (std::size_t col = 0; col < gate[row].size(); ++col) {
                const float x = gate[row][col];
                const float silu = x / (1.0F + std::exp(-x));
                gate[row][col] = silu * up[row][col];
            }
        }
        add_in_place(hidden, layer.down.apply(gate));
    }

    rms_norm(hidden, impl_->final_norm);

    // Tied output projection: token embedding matrix is reused for logits.
    Matrix logits(sequence, std::vector<float>(config_.vocabulary_size, 0.0F));
    for (std::size_t position = 0; position < sequence; ++position) {
        for (std::uint32_t token = 0; token < config_.vocabulary_size; ++token) {
            float score = 0.0F;
            for (std::uint32_t channel = 0; channel < width; ++channel) {
                score += hidden[position][channel] * impl_->token_embedding[token][channel];
            }
            logits[position][token] = score;
        }
    }
    return logits;
}

} // namespace queen::neural
