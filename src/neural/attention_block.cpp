#include "queen/neural/attention_block.hpp"

#include "queen/neural/linear.hpp"
#include "queen/neural/residual.hpp"
#include "queen/neural/rms_norm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace queen::neural {
namespace {

using Matrix = AttentionBlockMatrix;

void validate_matrix(const Matrix& matrix, std::size_t rows,
                     std::size_t columns, const char* name) {
    if (matrix.size() != rows) {
        throw std::invalid_argument(std::string("QUEEN ") + name +
                                    " row count mismatch");
    }
    for (const auto& row : matrix) {
        if (row.size() != columns) {
            throw std::invalid_argument(std::string("QUEEN ") + name +
                                        " must be rectangular with the expected width");
        }
    }
}

void validate_parameters(const Matrix& inputs,
                         const AttentionBlockParameters& parameters) {
    if (inputs.empty() || inputs.front().empty()) {
        throw std::invalid_argument("QUEEN attention block inputs must not be empty");
    }
    const std::size_t sequence = inputs.size();
    const std::size_t width = inputs.front().size();
    validate_matrix(inputs, sequence, width, "attention inputs");

    if (parameters.attention_head_count == 0 ||
        width % parameters.attention_head_count != 0) {
        throw std::invalid_argument(
            "QUEEN attention width must be divisible by a positive head count");
    }
    if (!(parameters.norm_epsilon > 0.0F) ||
        !std::isfinite(parameters.norm_epsilon)) {
        throw std::invalid_argument(
            "QUEEN attention RMSNorm epsilon must be finite and positive");
    }
    if (parameters.norm_scale.size() != width) {
        throw std::invalid_argument("QUEEN attention RMSNorm scale width mismatch");
    }

    validate_matrix(parameters.query_weights, width, width,
                    "attention query weights");
    validate_matrix(parameters.key_weights, width, width,
                    "attention key weights");
    validate_matrix(parameters.value_weights, width, width,
                    "attention value weights");
    validate_matrix(parameters.output_weights, width, width,
                    "attention output weights");
    if (parameters.query_bias.size() != width ||
        parameters.key_bias.size() != width ||
        parameters.value_bias.size() != width ||
        parameters.output_bias.size() != width) {
        throw std::invalid_argument("QUEEN attention projection bias width mismatch");
    }
}

Matrix linear_forward(const Matrix& inputs, const Matrix& weights,
                      const std::vector<float>& bias) {
    Matrix outputs(inputs.size(), std::vector<float>(weights.size(), 0.0F));
    for (std::size_t row = 0; row < inputs.size(); ++row) {
        for (std::size_t out = 0; out < weights.size(); ++out) {
            float value = bias[out];
            for (std::size_t in = 0; in < inputs[row].size(); ++in) {
                value += inputs[row][in] * weights[out][in];
            }
            outputs[row][out] = value;
        }
    }
    return outputs;
}

Matrix rms_norm_forward(const Matrix& inputs, const std::vector<float>& scale,
                        float epsilon) {
    Matrix outputs = inputs;
    const float inverse_width = 1.0F / static_cast<float>(scale.size());
    for (auto& row : outputs) {
        float mean_square = 0.0F;
        for (float value : row) mean_square += value * value;
        mean_square *= inverse_width;
        const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t col = 0; col < row.size(); ++col) {
            row[col] *= inverse_rms * scale[col];
        }
    }
    return outputs;
}

void add_in_place(Matrix& target, const Matrix& branch) {
    for (std::size_t row = 0; row < target.size(); ++row) {
        for (std::size_t col = 0; col < target[row].size(); ++col) {
            target[row][col] += branch[row][col];
        }
    }
}

} // namespace

AttentionBlockForwardResult attention_block_forward(
    const AttentionBlockMatrix& inputs,
    const AttentionBlockParameters& parameters) {
    validate_parameters(inputs, parameters);

    const std::size_t sequence = inputs.size();
    const std::size_t width = inputs.front().size();
    const std::size_t heads = parameters.attention_head_count;
    const std::size_t head_width = width / heads;
    const float attention_scale =
        1.0F / std::sqrt(static_cast<float>(head_width));

    AttentionBlockForwardResult result;
    result.cache.residual_inputs = inputs;
    result.cache.normalized_inputs =
        rms_norm_forward(inputs, parameters.norm_scale, parameters.norm_epsilon);
    result.cache.query =
        linear_forward(result.cache.normalized_inputs,
                       parameters.query_weights, parameters.query_bias);
    result.cache.key =
        linear_forward(result.cache.normalized_inputs,
                       parameters.key_weights, parameters.key_bias);
    result.cache.value =
        linear_forward(result.cache.normalized_inputs,
                       parameters.value_weights, parameters.value_bias);

    result.cache.attention_probabilities.assign(
        heads, Matrix(sequence, std::vector<float>(sequence, 0.0F)));
    result.cache.attended.assign(sequence, std::vector<float>(width, 0.0F));

    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t offset = head * head_width;
        Matrix& probabilities = result.cache.attention_probabilities[head];

        for (std::size_t query_position = 0;
             query_position < sequence; ++query_position) {
            std::vector<float> scores(query_position + 1U, 0.0F);
            float maximum = -std::numeric_limits<float>::infinity();

            for (std::size_t key_position = 0;
                 key_position <= query_position; ++key_position) {
                float score = 0.0F;
                for (std::size_t dim = 0; dim < head_width; ++dim) {
                    score += result.cache.query[query_position][offset + dim] *
                             result.cache.key[key_position][offset + dim];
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
            for (std::size_t key_position = 0;
                 key_position <= query_position; ++key_position) {
                const float probability = scores[key_position] / denominator;
                probabilities[query_position][key_position] = probability;
                for (std::size_t dim = 0; dim < head_width; ++dim) {
                    result.cache.attended[query_position][offset + dim] +=
                        probability * result.cache.value[key_position][offset + dim];
                }
            }
        }
    }

    result.cache.branch_outputs =
        linear_forward(result.cache.attended, parameters.output_weights,
                       parameters.output_bias);
    result.outputs = inputs;
    add_in_place(result.outputs, result.cache.branch_outputs);
    return result;
}

AttentionBlockGradients attention_block_backward(
    const AttentionBlockCache& cache,
    const AttentionBlockParameters& parameters,
    const AttentionBlockMatrix& output_gradients) {
    validate_parameters(cache.residual_inputs, parameters);

    const std::size_t sequence = cache.residual_inputs.size();
    const std::size_t width = cache.residual_inputs.front().size();
    const std::size_t heads = parameters.attention_head_count;
    const std::size_t head_width = width / heads;
    const float attention_scale =
        1.0F / std::sqrt(static_cast<float>(head_width));

    validate_matrix(cache.normalized_inputs, sequence, width,
                    "attention normalized cache");
    validate_matrix(cache.query, sequence, width, "attention query cache");
    validate_matrix(cache.key, sequence, width, "attention key cache");
    validate_matrix(cache.value, sequence, width, "attention value cache");
    validate_matrix(cache.attended, sequence, width, "attention context cache");
    validate_matrix(cache.branch_outputs, sequence, width,
                    "attention residual branch cache");
    validate_matrix(output_gradients, sequence, width,
                    "attention output gradients");
    if (cache.attention_probabilities.size() != heads) {
        throw std::invalid_argument("QUEEN attention probability head count mismatch");
    }
    for (const auto& probabilities : cache.attention_probabilities) {
        validate_matrix(probabilities, sequence, sequence,
                        "attention probability cache");
    }

    const auto residual_gradients =
        residual_add_backward(cache.residual_inputs, cache.branch_outputs,
                              output_gradients);
    const auto output_projection_gradients =
        linear_backward(cache.attended, parameters.output_weights,
                        residual_gradients.branch_gradients);

    Matrix query_gradients(sequence, std::vector<float>(width, 0.0F));
    Matrix key_gradients(sequence, std::vector<float>(width, 0.0F));
    Matrix value_gradients(sequence, std::vector<float>(width, 0.0F));

    // Differentiate context = softmax(Q*K^T/sqrt(d))*V separately per head.
    // The loops stop at key_position <= query_position, so masked future
    // positions receive neither probabilities nor gradients.
    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t offset = head * head_width;
        const Matrix& probabilities = cache.attention_probabilities[head];

        for (std::size_t query_position = 0;
             query_position < sequence; ++query_position) {
            std::vector<float> probability_gradients(query_position + 1U, 0.0F);
            float softmax_projection = 0.0F;

            for (std::size_t key_position = 0;
                 key_position <= query_position; ++key_position) {
                float probability_gradient = 0.0F;
                for (std::size_t dim = 0; dim < head_width; ++dim) {
                    probability_gradient +=
                        output_projection_gradients.input_gradients[query_position][offset + dim] *
                        cache.value[key_position][offset + dim];
                    value_gradients[key_position][offset + dim] +=
                        probabilities[query_position][key_position] *
                        output_projection_gradients.input_gradients[query_position][offset + dim];
                }
                probability_gradients[key_position] = probability_gradient;
                softmax_projection +=
                    probability_gradient * probabilities[query_position][key_position];
            }

            for (std::size_t key_position = 0;
                 key_position <= query_position; ++key_position) {
                const float probability = probabilities[query_position][key_position];
                const float score_gradient =
                    probability * (probability_gradients[key_position] - softmax_projection);

                for (std::size_t dim = 0; dim < head_width; ++dim) {
                    query_gradients[query_position][offset + dim] +=
                        attention_scale * score_gradient *
                        cache.key[key_position][offset + dim];
                    key_gradients[key_position][offset + dim] +=
                        attention_scale * score_gradient *
                        cache.query[query_position][offset + dim];
                }
            }
        }
    }

    const auto query_projection_gradients =
        linear_backward(cache.normalized_inputs, parameters.query_weights,
                        query_gradients);
    const auto key_projection_gradients =
        linear_backward(cache.normalized_inputs, parameters.key_weights,
                        key_gradients);
    const auto value_projection_gradients =
        linear_backward(cache.normalized_inputs, parameters.value_weights,
                        value_gradients);

    Matrix normalized_gradients = query_projection_gradients.input_gradients;
    for (std::size_t row = 0; row < sequence; ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            normalized_gradients[row][col] +=
                key_projection_gradients.input_gradients[row][col] +
                value_projection_gradients.input_gradients[row][col];
        }
    }

    const auto norm_gradients =
        rms_norm_backward(cache.residual_inputs, parameters.norm_scale,
                          normalized_gradients, parameters.norm_epsilon);

    AttentionBlockGradients result;
    result.input_gradients = residual_gradients.skip_gradients;
    for (std::size_t row = 0; row < sequence; ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            result.input_gradients[row][col] +=
                norm_gradients.input_gradients[row][col];
        }
    }

    result.norm_scale_gradients = norm_gradients.scale_gradients;
    result.query_weight_gradients = query_projection_gradients.weight_gradients;
    result.query_bias_gradients = query_projection_gradients.bias_gradients;
    result.key_weight_gradients = key_projection_gradients.weight_gradients;
    result.key_bias_gradients = key_projection_gradients.bias_gradients;
    result.value_weight_gradients = value_projection_gradients.weight_gradients;
    result.value_bias_gradients = value_projection_gradients.bias_gradients;
    result.output_weight_gradients = output_projection_gradients.weight_gradients;
    result.output_bias_gradients = output_projection_gradients.bias_gradients;
    return result;
}

} // namespace queen::neural
