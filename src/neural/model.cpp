#include "queen/neural/model.hpp"

#include "queen/neural/cross_entropy.hpp"
#include "queen/neural/rms_norm.hpp"
#include "queen/neural/tied_projection.hpp"
#include "queen/neural/transformer_layer_block.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace queen::neural {
namespace {

using Matrix = std::vector<std::vector<float>>;

Matrix make_matrix(std::size_t rows, std::size_t columns,
                   std::mt19937_64& rng, float standard_deviation) {
    std::normal_distribution<float> distribution(0.0F, standard_deviation);
    Matrix result(rows, std::vector<float>(columns, 0.0F));
    for (auto& row : result) {
        for (float& value : row) value = distribution(rng);
    }
    return result;
}

Matrix make_linear_weights(std::size_t output, std::size_t input,
                           std::mt19937_64& rng) {
    const float scale = std::sqrt(
        2.0F / static_cast<float>(input + output));
    return make_matrix(output, input, rng, scale);
}

void add_squared_norm(const std::vector<float>& values, double& sum) {
    for (float value : values) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("QUEEN encountered a non-finite gradient");
        }
        sum += static_cast<double>(value) * value;
    }
}

void add_squared_norm(const Matrix& values, double& sum) {
    for (const auto& row : values) add_squared_norm(row, sum);
}

void update_parameters(std::vector<float>& parameters,
                       const std::vector<float>& gradients, float rate) {
    if (parameters.size() != gradients.size()) {
        throw std::logic_error("QUEEN optimizer vector shape mismatch");
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const float updated = parameters[i] - rate * gradients[i];
        if (!std::isfinite(updated)) {
            throw std::runtime_error("QUEEN optimizer produced a non-finite parameter");
        }
        parameters[i] = updated;
    }
}

void update_parameters(Matrix& parameters, const Matrix& gradients, float rate) {
    if (parameters.size() != gradients.size()) {
        throw std::logic_error("QUEEN optimizer matrix row mismatch");
    }
    for (std::size_t row = 0; row < parameters.size(); ++row) {
        update_parameters(parameters[row], gradients[row], rate);
    }
}

void add_row_in_place(std::vector<float>& target,
                      const std::vector<float>& contribution) {
    if (target.size() != contribution.size()) {
        throw std::logic_error("QUEEN embedding gradient width mismatch");
    }
    for (std::size_t i = 0; i < target.size(); ++i) {
        target[i] += contribution[i];
    }
}

void add_vector_in_place(std::vector<float>& target,
                         const std::vector<float>& contribution) {
    if (target.size() != contribution.size()) {
        throw std::logic_error("QUEEN accumulated gradient vector shape mismatch");
    }
    for (std::size_t index = 0; index < target.size(); ++index) {
        target[index] += contribution[index];
    }
}

void add_matrix_in_place(Matrix& target, const Matrix& contribution) {
    if (target.size() != contribution.size()) {
        throw std::logic_error("QUEEN accumulated gradient matrix row mismatch");
    }
    for (std::size_t row = 0; row < target.size(); ++row) {
        add_vector_in_place(target[row], contribution[row]);
    }
}

void scale_vector_in_place(std::vector<float>& values, float scale) {
    for (float& value : values) value *= scale;
}

void scale_matrix_in_place(Matrix& values, float scale) {
    for (auto& row : values) scale_vector_in_place(row, scale);
}

void add_layer_parameter_gradients(
    TransformerLayerBlockGradients& target,
    const TransformerLayerBlockGradients& contribution) {
    auto& attention = target.attention;
    const auto& source_attention = contribution.attention;
    add_vector_in_place(attention.norm_scale_gradients,
                        source_attention.norm_scale_gradients);
    add_matrix_in_place(attention.query_weight_gradients,
                        source_attention.query_weight_gradients);
    add_vector_in_place(attention.query_bias_gradients,
                        source_attention.query_bias_gradients);
    add_matrix_in_place(attention.key_weight_gradients,
                        source_attention.key_weight_gradients);
    add_vector_in_place(attention.key_bias_gradients,
                        source_attention.key_bias_gradients);
    add_matrix_in_place(attention.value_weight_gradients,
                        source_attention.value_weight_gradients);
    add_vector_in_place(attention.value_bias_gradients,
                        source_attention.value_bias_gradients);
    add_matrix_in_place(attention.output_weight_gradients,
                        source_attention.output_weight_gradients);
    add_vector_in_place(attention.output_bias_gradients,
                        source_attention.output_bias_gradients);

    auto& feed_forward = target.feed_forward;
    const auto& source_feed_forward = contribution.feed_forward;
    add_vector_in_place(feed_forward.norm_scale_gradients,
                        source_feed_forward.norm_scale_gradients);
    add_matrix_in_place(feed_forward.gate_weight_gradients,
                        source_feed_forward.gate_weight_gradients);
    add_vector_in_place(feed_forward.gate_bias_gradients,
                        source_feed_forward.gate_bias_gradients);
    add_matrix_in_place(feed_forward.up_weight_gradients,
                        source_feed_forward.up_weight_gradients);
    add_vector_in_place(feed_forward.up_bias_gradients,
                        source_feed_forward.up_bias_gradients);
    add_matrix_in_place(feed_forward.down_weight_gradients,
                        source_feed_forward.down_weight_gradients);
    add_vector_in_place(feed_forward.down_bias_gradients,
                        source_feed_forward.down_bias_gradients);
}

void scale_layer_parameter_gradients(TransformerLayerBlockGradients& gradients,
                                     float scale) {
    auto& attention = gradients.attention;
    scale_vector_in_place(attention.norm_scale_gradients, scale);
    scale_matrix_in_place(attention.query_weight_gradients, scale);
    scale_vector_in_place(attention.query_bias_gradients, scale);
    scale_matrix_in_place(attention.key_weight_gradients, scale);
    scale_vector_in_place(attention.key_bias_gradients, scale);
    scale_matrix_in_place(attention.value_weight_gradients, scale);
    scale_vector_in_place(attention.value_bias_gradients, scale);
    scale_matrix_in_place(attention.output_weight_gradients, scale);
    scale_vector_in_place(attention.output_bias_gradients, scale);

    auto& feed_forward = gradients.feed_forward;
    scale_vector_in_place(feed_forward.norm_scale_gradients, scale);
    scale_matrix_in_place(feed_forward.gate_weight_gradients, scale);
    scale_vector_in_place(feed_forward.gate_bias_gradients, scale);
    scale_matrix_in_place(feed_forward.up_weight_gradients, scale);
    scale_vector_in_place(feed_forward.up_bias_gradients, scale);
    scale_matrix_in_place(feed_forward.down_weight_gradients, scale);
    scale_vector_in_place(feed_forward.down_bias_gradients, scale);
}

void add_layer_gradient_norm(const TransformerLayerBlockGradients& gradients,
                             double& sum) {
    const auto& attention = gradients.attention;
    add_squared_norm(attention.norm_scale_gradients, sum);
    add_squared_norm(attention.query_weight_gradients, sum);
    add_squared_norm(attention.query_bias_gradients, sum);
    add_squared_norm(attention.key_weight_gradients, sum);
    add_squared_norm(attention.key_bias_gradients, sum);
    add_squared_norm(attention.value_weight_gradients, sum);
    add_squared_norm(attention.value_bias_gradients, sum);
    add_squared_norm(attention.output_weight_gradients, sum);
    add_squared_norm(attention.output_bias_gradients, sum);

    const auto& feed_forward = gradients.feed_forward;
    add_squared_norm(feed_forward.norm_scale_gradients, sum);
    add_squared_norm(feed_forward.gate_weight_gradients, sum);
    add_squared_norm(feed_forward.gate_bias_gradients, sum);
    add_squared_norm(feed_forward.up_weight_gradients, sum);
    add_squared_norm(feed_forward.up_bias_gradients, sum);
    add_squared_norm(feed_forward.down_weight_gradients, sum);
    add_squared_norm(feed_forward.down_bias_gradients, sum);
}

void apply_layer_update(TransformerLayerBlockParameters& parameters,
                        const TransformerLayerBlockGradients& gradients,
                        float rate) {
    auto& attention = parameters.attention;
    const auto& attention_gradients = gradients.attention;
    update_parameters(attention.norm_scale, attention_gradients.norm_scale_gradients, rate);
    update_parameters(attention.query_weights, attention_gradients.query_weight_gradients, rate);
    update_parameters(attention.query_bias, attention_gradients.query_bias_gradients, rate);
    update_parameters(attention.key_weights, attention_gradients.key_weight_gradients, rate);
    update_parameters(attention.key_bias, attention_gradients.key_bias_gradients, rate);
    update_parameters(attention.value_weights, attention_gradients.value_weight_gradients, rate);
    update_parameters(attention.value_bias, attention_gradients.value_bias_gradients, rate);
    update_parameters(attention.output_weights, attention_gradients.output_weight_gradients, rate);
    update_parameters(attention.output_bias, attention_gradients.output_bias_gradients, rate);

    auto& feed_forward = parameters.feed_forward;
    const auto& feed_forward_gradients = gradients.feed_forward;
    update_parameters(feed_forward.norm_scale, feed_forward_gradients.norm_scale_gradients, rate);
    update_parameters(feed_forward.gate_weights, feed_forward_gradients.gate_weight_gradients, rate);
    update_parameters(feed_forward.gate_bias, feed_forward_gradients.gate_bias_gradients, rate);
    update_parameters(feed_forward.up_weights, feed_forward_gradients.up_weight_gradients, rate);
    update_parameters(feed_forward.up_bias, feed_forward_gradients.up_bias_gradients, rate);
    update_parameters(feed_forward.down_weights, feed_forward_gradients.down_weight_gradients, rate);
    update_parameters(feed_forward.down_bias, feed_forward_gradients.down_bias_gradients, rate);
}

struct ParameterGradientView {
    std::vector<float>* parameters = nullptr;
    const std::vector<float>* gradients = nullptr;
    bool decay = false;
};

void add_parameter_view(std::vector<ParameterGradientView>& views,
                        std::vector<float>& parameters,
                        const std::vector<float>& gradients,
                        bool decay) {
    if (parameters.size() != gradients.size()) {
        throw std::logic_error("QUEEN AdamW parameter/gradient shape mismatch");
    }
    views.push_back({&parameters, &gradients, decay});
}

void add_matrix_views(std::vector<ParameterGradientView>& views,
                      Matrix& parameters,
                      const Matrix& gradients,
                      bool decay) {
    if (parameters.size() != gradients.size()) {
        throw std::logic_error("QUEEN AdamW matrix row mismatch");
    }
    for (std::size_t row = 0; row < parameters.size(); ++row) {
        add_parameter_view(views, parameters[row], gradients[row], decay);
    }
}

std::size_t parameter_view_size(
    const std::vector<ParameterGradientView>& views) {
    std::size_t total = 0;
    for (const auto& view : views) {
        if (view.parameters == nullptr || view.gradients == nullptr ||
            view.parameters->size() != view.gradients->size() ||
            view.parameters->size() > std::numeric_limits<std::size_t>::max() - total) {
            throw std::logic_error("QUEEN AdamW parameter layout is invalid");
        }
        total += view.parameters->size();
    }
    return total;
}

void validate_adamw_config(const AdamWConfig& config) {
    if (!std::isfinite(config.beta1) || config.beta1 < 0.0F ||
        config.beta1 >= 1.0F ||
        !std::isfinite(config.beta2) || config.beta2 < 0.0F ||
        config.beta2 >= 1.0F ||
        !std::isfinite(config.epsilon) || !(config.epsilon > 0.0F) ||
        !std::isfinite(config.weight_decay) || config.weight_decay < 0.0F ||
        config.weight_decay > 1.0F) {
        throw std::invalid_argument(
            "QUEEN AdamW requires beta1,beta2 in [0,1), epsilon > 0, and weight_decay in [0,1]");
    }
}

bool same_adamw_config(const AdamWConfig& left, const AdamWConfig& right) {
    return left.beta1 == right.beta1 &&
           left.beta2 == right.beta2 &&
           left.epsilon == right.epsilon &&
           left.weight_decay == right.weight_decay;
}

void apply_adamw_update(
    const std::vector<ParameterGradientView>& views,
    std::vector<float>& first_moment,
    std::vector<float>& second_moment,
    std::uint64_t step,
    float learning_rate,
    float clipping_scale,
    const AdamWConfig& config) {
    const std::size_t count = parameter_view_size(views);
    if (first_moment.size() != count || second_moment.size() != count) {
        throw std::logic_error("QUEEN AdamW optimizer-state shape mismatch");
    }

    const double beta1_correction =
        1.0 - std::pow(static_cast<double>(config.beta1),
                       static_cast<double>(step));
    const double beta2_correction =
        1.0 - std::pow(static_cast<double>(config.beta2),
                       static_cast<double>(step));
    if (!(beta1_correction > 0.0) || !(beta2_correction > 0.0) ||
        !std::isfinite(beta1_correction) || !std::isfinite(beta2_correction)) {
        throw std::runtime_error("QUEEN AdamW bias correction is invalid");
    }

    const float inverse_beta1_correction =
        static_cast<float>(1.0 / beta1_correction);
    const float inverse_beta2_correction =
        static_cast<float>(1.0 / beta2_correction);
    std::size_t offset = 0;

    for (const auto& view : views) {
        auto& parameters = *view.parameters;
        const auto& gradients = *view.gradients;
        for (std::size_t index = 0; index < parameters.size(); ++index) {
            const float gradient = gradients[index] * clipping_scale;
            const float first = config.beta1 * first_moment[offset] +
                (1.0F - config.beta1) * gradient;
            const float second = config.beta2 * second_moment[offset] +
                (1.0F - config.beta2) * gradient * gradient;
            if (!std::isfinite(first) || !std::isfinite(second) || second < 0.0F) {
                throw std::runtime_error("QUEEN AdamW produced a non-finite moment");
            }

            const float corrected_first = first * inverse_beta1_correction;
            const float corrected_second = second * inverse_beta2_correction;
            const float adaptive_update =
                corrected_first / (std::sqrt(corrected_second) + config.epsilon);
            const float decay_update =
                view.decay ? config.weight_decay * parameters[index] : 0.0F;
            const float updated = parameters[index] -
                learning_rate * (adaptive_update + decay_update);
            if (!std::isfinite(updated)) {
                throw std::runtime_error("QUEEN AdamW produced a non-finite parameter");
            }

            first_moment[offset] = first;
            second_moment[offset] = second;
            parameters[index] = updated;
            ++offset;
        }
    }
}

} // namespace

struct Model::Impl {
    struct ForwardCache {
        Matrix initial_embeddings;
        std::vector<TransformerLayerBlockCache> layer_caches;
        Matrix final_norm_inputs;
        Matrix normalized_hidden;
        Matrix logits;
    };

    Matrix token_embeddings;
    Matrix position_embeddings;
    std::vector<TransformerLayerBlockParameters> layers;
    std::vector<float> final_norm;
    std::uint64_t training_step_count = 0;

    // Flattened moments follow the same stable parameter traversal used by
    // checkpoint serialization and train_step_impl.
    std::vector<float> adamw_first_moment;
    std::vector<float> adamw_second_moment;
    std::uint64_t adamw_step_count = 0;
    AdamWConfig adamw_config;
    bool adamw_initialized = false;
    TrainingProgress training_progress;

    explicit Impl(const ModelConfig& config) {
        std::mt19937_64 rng(config.initialization_seed);
        const std::size_t vocabulary = config.vocabulary_size;
        const std::size_t context = config.context_length;
        const std::size_t width = config.embedding_dim;
        const std::size_t hidden = width * 4U;
        const float embedding_scale =
            1.0F / std::sqrt(static_cast<float>(width));

        token_embeddings = make_matrix(vocabulary, width, rng, embedding_scale);
        position_embeddings = make_matrix(context, width, rng, embedding_scale);
        final_norm.assign(width, 1.0F);
        layers.reserve(config.layer_count);

        for (std::uint32_t index = 0; index < config.layer_count; ++index) {
            TransformerLayerBlockParameters layer;
            auto& attention = layer.attention;
            attention.attention_head_count = config.attention_head_count;
            attention.norm_scale.assign(width, 1.0F);
            attention.query_weights = make_linear_weights(width, width, rng);
            attention.key_weights = make_linear_weights(width, width, rng);
            attention.value_weights = make_linear_weights(width, width, rng);
            attention.output_weights = make_linear_weights(width, width, rng);
            attention.query_bias.assign(width, 0.0F);
            attention.key_bias.assign(width, 0.0F);
            attention.value_bias.assign(width, 0.0F);
            attention.output_bias.assign(width, 0.0F);

            auto& feed_forward = layer.feed_forward;
            feed_forward.norm_scale.assign(width, 1.0F);
            feed_forward.gate_weights = make_linear_weights(hidden, width, rng);
            feed_forward.up_weights = make_linear_weights(hidden, width, rng);
            feed_forward.down_weights = make_linear_weights(width, hidden, rng);
            feed_forward.gate_bias.assign(hidden, 0.0F);
            feed_forward.up_bias.assign(hidden, 0.0F);
            feed_forward.down_bias.assign(width, 0.0F);
            layers.push_back(std::move(layer));
        }
    }

    ForwardCache run(const ModelConfig& config,
                     const std::vector<std::uint32_t>& token_ids,
                     bool last_position_only = false) const {
        if (token_ids.empty()) {
            throw std::invalid_argument("QUEEN model input sequence must not be empty");
        }
        if (token_ids.size() > config.context_length) {
            throw std::length_error("QUEEN input exceeds configured context length");
        }

        const std::size_t sequence = token_ids.size();
        const std::size_t width = config.embedding_dim;
        ForwardCache cache;
        cache.initial_embeddings.assign(sequence, std::vector<float>(width, 0.0F));

        for (std::size_t position = 0; position < sequence; ++position) {
            const std::uint32_t token = token_ids[position];
            if (token >= config.vocabulary_size) {
                throw std::out_of_range("QUEEN token ID exceeds vocabulary size");
            }
            for (std::size_t channel = 0; channel < width; ++channel) {
                cache.initial_embeddings[position][channel] =
                    token_embeddings[token][channel] +
                    position_embeddings[position][channel];
            }
        }

        Matrix hidden = cache.initial_embeddings;
        cache.layer_caches.reserve(layers.size());
        for (const auto& layer : layers) {
            auto result = transformer_layer_block_forward(hidden, layer);
            hidden = std::move(result.outputs);
            cache.layer_caches.push_back(std::move(result.cache));
        }

        cache.final_norm_inputs = hidden;
        cache.normalized_hidden = hidden;
        constexpr float epsilon = 1.0e-5F;
        const float inverse_width = 1.0F / static_cast<float>(width);
        for (auto& row : cache.normalized_hidden) {
            float mean_square = 0.0F;
            for (float value : row) mean_square += value * value;
            mean_square *= inverse_width;
            const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
            for (std::size_t channel = 0; channel < width; ++channel) {
                row[channel] *= inverse_rms * final_norm[channel];
            }
        }

        cache.logits.resize(sequence);
        const std::size_t first_position = last_position_only ? sequence - 1U : 0U;
        for (std::size_t position = first_position; position < sequence; ++position) {
            cache.logits[position].assign(config.vocabulary_size, 0.0F);
            for (std::size_t token = 0; token < config.vocabulary_size; ++token) {
                float score = 0.0F;
                for (std::size_t channel = 0; channel < width; ++channel) {
                    score += cache.normalized_hidden[position][channel] *
                             token_embeddings[token][channel];
                }
                cache.logits[position][token] = score;
            }
        }
        return cache;
    }
};

Model::Model(ModelConfig config) : config_(config) {
    if (config_.vocabulary_size < 2 || config_.context_length == 0 ||
        config_.embedding_dim == 0 || config_.layer_count == 0 ||
        config_.attention_head_count == 0) {
        throw std::invalid_argument("QUEEN model dimensions must be positive");
    }
    if (config_.embedding_dim % config_.attention_head_count != 0) {
        throw std::invalid_argument(
            "embedding_dim must be divisible by attention_head_count");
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
    return impl_->run(config_, token_ids).logits;
}

std::vector<float>
Model::forward_last_logits(const std::vector<std::uint32_t>& token_ids) const {
    auto cache = impl_->run(config_, token_ids, true);
    return std::move(cache.logits.back());
}

float Model::evaluate_loss(
    const std::vector<std::uint32_t>& token_ids,
    const std::vector<std::uint32_t>& targets) const {
    const auto cache = impl_->run(config_, token_ids);
    return causal_cross_entropy(cache.logits, targets).mean_loss;
}

ModelTrainingResult Model::train_step(
    const std::vector<std::uint32_t>& token_ids,
    const std::vector<std::uint32_t>& targets,
    float learning_rate) {
    return train_step_impl(token_ids, targets, learning_rate, false, AdamWConfig{});
}

ModelTrainingResult Model::train_step_adamw(
    const std::vector<std::uint32_t>& token_ids,
    const std::vector<std::uint32_t>& targets,
    float learning_rate,
    const AdamWConfig& optimizer_config) {
    return train_step_impl(token_ids, targets, learning_rate, true, optimizer_config);
}

ModelTrainingResult Model::train_batch_adamw(
    const std::vector<TrainingExample>& examples,
    float learning_rate,
    const AdamWConfig& optimizer_config) {
    return train_batch_impl(examples, learning_rate, true, optimizer_config);
}

ModelTrainingResult Model::train_step_impl(
    const std::vector<std::uint32_t>& token_ids,
    const std::vector<std::uint32_t>& targets,
    float learning_rate,
    bool use_adamw,
    const AdamWConfig& optimizer_config) {
    const TrainingExample example{token_ids, targets};
    return train_batch_impl(std::vector<TrainingExample>{example},
                            learning_rate, use_adamw, optimizer_config);
}

ModelTrainingResult Model::train_batch_impl(
    const std::vector<TrainingExample>& examples,
    float learning_rate,
    bool use_adamw,
    const AdamWConfig& optimizer_config) {
    if (!(learning_rate > 0.0F) || !std::isfinite(learning_rate) ||
        learning_rate > 1.0F) {
        throw std::invalid_argument(
            "QUEEN learning rate must be finite and in (0, 1]");
    }
    if (examples.empty()) {
        throw std::invalid_argument("QUEEN training batch must not be empty");
    }
    if (use_adamw) validate_adamw_config(optimizer_config);
    if (!use_adamw && examples.size() != 1U) {
        throw std::invalid_argument("QUEEN SGD currently accepts one example per update");
    }
    if (impl_->training_step_count == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("QUEEN training-step counter overflow");
    }

    Matrix token_embedding_gradients(
        impl_->token_embeddings.size(),
        std::vector<float>(config_.embedding_dim, 0.0F));
    Matrix position_embedding_gradients(
        impl_->position_embeddings.size(),
        std::vector<float>(config_.embedding_dim, 0.0F));
    std::vector<float> final_norm_gradients(
        impl_->final_norm.size(), 0.0F);
    std::vector<TransformerLayerBlockGradients> layer_gradients(
        impl_->layers.size());

    double weighted_loss_sum = 0.0;
    std::uint64_t total_tokens = 0;
    bool first_example = true;

    for (const auto& example : examples) {
        if (example.token_ids.empty() ||
            example.token_ids.size() != example.targets.size()) {
            throw std::invalid_argument(
                "QUEEN batch examples require matching non-empty inputs and targets");
        }
        const std::uint64_t example_tokens =
            static_cast<std::uint64_t>(example.token_ids.size());
        if (example_tokens > std::numeric_limits<std::uint64_t>::max() - total_tokens) {
            throw std::overflow_error("QUEEN batch token count overflow");
        }

        const auto cache = impl_->run(config_, example.token_ids);
        auto objective = causal_cross_entropy(cache.logits, example.targets);
        weighted_loss_sum +=
            static_cast<double>(objective.mean_loss) *
            static_cast<double>(example_tokens);

        // causal_cross_entropy returns the derivative of a per-example mean.
        // Scale each logit derivative by its token count so the accumulated
        // parameter gradients represent a token-weighted sum across the batch.
        const float token_scale = static_cast<float>(example_tokens);
        for (auto& row : objective.logit_gradients) {
            scale_vector_in_place(row, token_scale);
        }

        const auto tied_gradients = tied_output_projection_backward(
            cache.normalized_hidden, impl_->token_embeddings,
            objective.logit_gradients);
        const auto final_norm_result = rms_norm_backward(
            cache.final_norm_inputs, impl_->final_norm,
            tied_gradients.hidden_gradients);

        Matrix hidden_gradients = final_norm_result.input_gradients;
        std::vector<TransformerLayerBlockGradients> example_layer_gradients(
            impl_->layers.size());

        for (std::size_t reverse = impl_->layers.size(); reverse > 0; --reverse) {
            const std::size_t index = reverse - 1U;
            example_layer_gradients[index] = transformer_layer_block_backward(
                cache.layer_caches[index], impl_->layers[index], hidden_gradients);
            hidden_gradients = example_layer_gradients[index].input_gradients;
        }

        add_matrix_in_place(token_embedding_gradients,
                            tied_gradients.embedding_gradients);
        for (std::size_t position = 0; position < example.token_ids.size(); ++position) {
            add_row_in_place(token_embedding_gradients[example.token_ids[position]],
                             hidden_gradients[position]);
            add_row_in_place(position_embedding_gradients[position],
                             hidden_gradients[position]);
        }
        add_vector_in_place(final_norm_gradients,
                            final_norm_result.scale_gradients);

        if (first_example) {
            layer_gradients = std::move(example_layer_gradients);
            first_example = false;
        } else {
            for (std::size_t index = 0; index < layer_gradients.size(); ++index) {
                add_layer_parameter_gradients(layer_gradients[index],
                                              example_layer_gradients[index]);
            }
        }

        total_tokens += example_tokens;
    }

    if (total_tokens == 0U) {
        throw std::logic_error("QUEEN training batch contains no target tokens");
    }
    const float inverse_total_tokens = 1.0F / static_cast<float>(total_tokens);
    scale_matrix_in_place(token_embedding_gradients, inverse_total_tokens);
    scale_matrix_in_place(position_embedding_gradients, inverse_total_tokens);
    scale_vector_in_place(final_norm_gradients, inverse_total_tokens);
    for (auto& gradients : layer_gradients) {
        scale_layer_parameter_gradients(gradients, inverse_total_tokens);
    }

    double squared_norm = 0.0;
    add_squared_norm(token_embedding_gradients, squared_norm);
    add_squared_norm(position_embedding_gradients, squared_norm);
    add_squared_norm(final_norm_gradients, squared_norm);
    for (const auto& gradients : layer_gradients) {
        add_layer_gradient_norm(gradients, squared_norm);
    }
    const double norm = std::sqrt(squared_norm);
    if (!std::isfinite(norm)) {
        throw std::runtime_error("QUEEN gradient norm is not finite");
    }
    const float gradient_norm = static_cast<float>(norm);
    const float clipping_scale =
        norm > 1.0 ? static_cast<float>(1.0 / norm) : 1.0F;

    if (!use_adamw) {
        // Switching back to plain SGD invalidates AdamW's accumulated moments.
        impl_->adamw_first_moment.clear();
        impl_->adamw_second_moment.clear();
        impl_->adamw_step_count = 0;
        impl_->adamw_initialized = false;

        const float effective_rate = learning_rate * clipping_scale;
        update_parameters(impl_->token_embeddings, token_embedding_gradients,
                          effective_rate);
        update_parameters(impl_->position_embeddings, position_embedding_gradients,
                          effective_rate);
        update_parameters(impl_->final_norm, final_norm_gradients, effective_rate);
        for (std::size_t index = 0; index < impl_->layers.size(); ++index) {
            apply_layer_update(impl_->layers[index], layer_gradients[index],
                               effective_rate);
        }
    } else {
        if (impl_->adamw_initialized &&
            !same_adamw_config(impl_->adamw_config, optimizer_config)) {
            throw std::invalid_argument(
                "QUEEN AdamW beta1, beta2, epsilon, and weight_decay must match the saved optimizer state");
        }

        std::vector<ParameterGradientView> views;
        views.reserve(1U + impl_->position_embeddings.size() +
                      1U + impl_->layers.size() * 18U);
        add_matrix_views(views, impl_->token_embeddings,
                         token_embedding_gradients, true);
        add_matrix_views(views, impl_->position_embeddings,
                         position_embedding_gradients, true);
        add_parameter_view(views, impl_->final_norm,
                           final_norm_gradients, false);

        for (std::size_t index = 0; index < impl_->layers.size(); ++index) {
            auto& layer = impl_->layers[index];
            const auto& gradients = layer_gradients[index];

            auto& attention = layer.attention;
            const auto& attention_gradients = gradients.attention;
            add_parameter_view(views, attention.norm_scale,
                               attention_gradients.norm_scale_gradients, false);
            add_matrix_views(views, attention.query_weights,
                             attention_gradients.query_weight_gradients, true);
            add_parameter_view(views, attention.query_bias,
                               attention_gradients.query_bias_gradients, false);
            add_matrix_views(views, attention.key_weights,
                             attention_gradients.key_weight_gradients, true);
            add_parameter_view(views, attention.key_bias,
                               attention_gradients.key_bias_gradients, false);
            add_matrix_views(views, attention.value_weights,
                             attention_gradients.value_weight_gradients, true);
            add_parameter_view(views, attention.value_bias,
                               attention_gradients.value_bias_gradients, false);
            add_matrix_views(views, attention.output_weights,
                             attention_gradients.output_weight_gradients, true);
            add_parameter_view(views, attention.output_bias,
                               attention_gradients.output_bias_gradients, false);

            auto& feed_forward = layer.feed_forward;
            const auto& feed_forward_gradients = gradients.feed_forward;
            add_parameter_view(views, feed_forward.norm_scale,
                               feed_forward_gradients.norm_scale_gradients, false);
            add_matrix_views(views, feed_forward.gate_weights,
                             feed_forward_gradients.gate_weight_gradients, true);
            add_parameter_view(views, feed_forward.gate_bias,
                               feed_forward_gradients.gate_bias_gradients, false);
            add_matrix_views(views, feed_forward.up_weights,
                             feed_forward_gradients.up_weight_gradients, true);
            add_parameter_view(views, feed_forward.up_bias,
                               feed_forward_gradients.up_bias_gradients, false);
            add_matrix_views(views, feed_forward.down_weights,
                             feed_forward_gradients.down_weight_gradients, true);
            add_parameter_view(views, feed_forward.down_bias,
                               feed_forward_gradients.down_bias_gradients, false);
        }

        const std::size_t count = parameter_view_size(views);
        if (!impl_->adamw_initialized) {
            impl_->adamw_first_moment.assign(count, 0.0F);
            impl_->adamw_second_moment.assign(count, 0.0F);
            impl_->adamw_step_count = 0;
            impl_->adamw_config = optimizer_config;
            impl_->adamw_initialized = true;
        }
        if (impl_->adamw_step_count == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("QUEEN AdamW step counter overflow");
        }

        const std::uint64_t next_optimizer_step = impl_->adamw_step_count + 1U;
        apply_adamw_update(views, impl_->adamw_first_moment,
                           impl_->adamw_second_moment,
                           next_optimizer_step, learning_rate,
                           clipping_scale, impl_->adamw_config);
        impl_->adamw_step_count = next_optimizer_step;
    }

    ++impl_->training_step_count;
    return {
        static_cast<float>(weighted_loss_sum / static_cast<double>(total_tokens)),
        gradient_norm,
        impl_->training_step_count
    };
}

const TrainingProgress& Model::training_progress() const noexcept {
    static const TrainingProgress empty_progress{};
    return impl_ ? impl_->training_progress : empty_progress;
}

void Model::set_training_progress(const TrainingProgress& progress) {
    if (!impl_) {
        throw std::logic_error("QUEEN cannot update progress on a moved-from model");
    }
    if (progress.initialized) {
        if (progress.corpus_bytes < 20U ||
            progress.training_bytes < 2U ||
            progress.training_bytes >= progress.corpus_bytes ||
            progress.context_length != config_.context_length ||
            progress.mini_batch_size == 0U ||
            progress.mini_batch_size > 128U ||
            progress.next_offset > progress.training_bytes ||
            (progress.next_offset != progress.training_bytes &&
             progress.next_offset % progress.context_length != 0U)) {
            throw std::invalid_argument("QUEEN trainer progress contains invalid corpus bounds or cursor data");
        }
    }
    impl_->training_progress = progress;
}

std::uint64_t Model::training_steps() const noexcept {
    return impl_ ? impl_->training_step_count : 0U;
}

std::uint64_t Model::optimizer_steps() const noexcept {
    return impl_ && impl_->adamw_initialized ? impl_->adamw_step_count : 0U;
}

#include "model_checkpoint.ipp"

} // namespace queen::neural
