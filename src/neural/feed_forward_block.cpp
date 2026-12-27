#include "queen/neural/feed_forward_block.hpp"

#include "queen/neural/linear.hpp"
#include "queen/neural/residual.hpp"
#include "queen/neural/rms_norm.hpp"
#include "queen/neural/swiglu.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace queen::neural {
namespace {

using Matrix = FeedForwardMatrix;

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
                         const FeedForwardBlockParameters& parameters) {
    if (inputs.empty() || inputs.front().empty()) {
        throw std::invalid_argument("QUEEN feed-forward block inputs must not be empty");
    }
    const std::size_t sequence = inputs.size();
    const std::size_t width = inputs.front().size();
    validate_matrix(inputs, sequence, width, "feed-forward inputs");

    if (!(parameters.norm_epsilon > 0.0F) ||
        !std::isfinite(parameters.norm_epsilon)) {
        throw std::invalid_argument("QUEEN feed-forward RMSNorm epsilon must be finite and positive");
    }
    if (parameters.norm_scale.size() != width ||
        parameters.gate_weights.empty() || parameters.up_weights.empty() ||
        parameters.down_weights.empty()) {
        throw std::invalid_argument("QUEEN feed-forward parameter dimensions are invalid");
    }

    const std::size_t hidden = parameters.gate_weights.size();
    validate_matrix(parameters.gate_weights, hidden, width, "feed-forward gate weights");
    validate_matrix(parameters.up_weights, hidden, width, "feed-forward up weights");
    validate_matrix(parameters.down_weights, width, hidden, "feed-forward down weights");

    if (parameters.gate_bias.size() != hidden ||
        parameters.up_bias.size() != hidden ||
        parameters.down_bias.size() != width) {
        throw std::invalid_argument("QUEEN feed-forward bias dimensions are invalid");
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

Matrix swiglu_forward(const Matrix& gate, const Matrix& up) {
    Matrix outputs(gate.size(), std::vector<float>(gate.front().size(), 0.0F));
    for (std::size_t row = 0; row < gate.size(); ++row) {
        for (std::size_t col = 0; col < gate[row].size(); ++col) {
            const float value = gate[row][col];
            const float silu = value / (1.0F + std::exp(-value));
            outputs[row][col] = silu * up[row][col];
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

FeedForwardBlockForwardResult feed_forward_block_forward(
    const FeedForwardMatrix& inputs,
    const FeedForwardBlockParameters& parameters) {
    validate_parameters(inputs, parameters);

    FeedForwardBlockForwardResult result;
    result.cache.residual_inputs = inputs;
    result.cache.normalized_inputs =
        rms_norm_forward(inputs, parameters.norm_scale, parameters.norm_epsilon);
    result.cache.gate_pre_activations =
        linear_forward(result.cache.normalized_inputs,
                       parameters.gate_weights, parameters.gate_bias);
    result.cache.up_pre_activations =
        linear_forward(result.cache.normalized_inputs,
                       parameters.up_weights, parameters.up_bias);
    result.cache.swiglu_outputs =
        swiglu_forward(result.cache.gate_pre_activations,
                       result.cache.up_pre_activations);
    result.cache.branch_outputs =
        linear_forward(result.cache.swiglu_outputs,
                       parameters.down_weights, parameters.down_bias);

    result.outputs = inputs;
    add_in_place(result.outputs, result.cache.branch_outputs);
    return result;
}

FeedForwardBlockGradients feed_forward_block_backward(
    const FeedForwardBlockCache& cache,
    const FeedForwardBlockParameters& parameters,
    const FeedForwardMatrix& output_gradients) {
    validate_parameters(cache.residual_inputs, parameters);

    const std::size_t sequence = cache.residual_inputs.size();
    const std::size_t width = cache.residual_inputs.front().size();
    const std::size_t hidden = parameters.gate_weights.size();

    validate_matrix(cache.normalized_inputs, sequence, width,
                    "feed-forward normalized cache");
    validate_matrix(cache.gate_pre_activations, sequence, hidden,
                    "feed-forward gate cache");
    validate_matrix(cache.up_pre_activations, sequence, hidden,
                    "feed-forward up cache");
    validate_matrix(cache.swiglu_outputs, sequence, hidden,
                    "feed-forward SwiGLU cache");
    validate_matrix(cache.branch_outputs, sequence, width,
                    "feed-forward residual branch cache");
    validate_matrix(output_gradients, sequence, width,
                    "feed-forward output gradients");

    const auto residual_gradients =
        residual_add_backward(cache.residual_inputs, cache.branch_outputs,
                              output_gradients);

    const auto down_gradients =
        linear_backward(cache.swiglu_outputs, parameters.down_weights,
                        residual_gradients.branch_gradients);
    const auto swiglu_gradients =
        swiglu_backward(cache.gate_pre_activations, cache.up_pre_activations,
                         down_gradients.input_gradients);

    const auto gate_gradients =
        linear_backward(cache.normalized_inputs, parameters.gate_weights,
                        swiglu_gradients.gate_gradients);
    const auto up_gradients =
        linear_backward(cache.normalized_inputs, parameters.up_weights,
                        swiglu_gradients.up_gradients);

    Matrix normalized_gradients = gate_gradients.input_gradients;
    for (std::size_t row = 0; row < sequence; ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            normalized_gradients[row][col] += up_gradients.input_gradients[row][col];
        }
    }

    const auto norm_gradients =
        rms_norm_backward(cache.residual_inputs, parameters.norm_scale,
                          normalized_gradients, parameters.norm_epsilon);

    FeedForwardBlockGradients result;
    result.input_gradients = residual_gradients.skip_gradients;
    for (std::size_t row = 0; row < sequence; ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            result.input_gradients[row][col] += norm_gradients.input_gradients[row][col];
        }
    }
    result.norm_scale_gradients = norm_gradients.scale_gradients;
    result.gate_weight_gradients = gate_gradients.weight_gradients;
    result.gate_bias_gradients = gate_gradients.bias_gradients;
    result.up_weight_gradients = up_gradients.weight_gradients;
    result.up_bias_gradients = up_gradients.bias_gradients;
    result.down_weight_gradients = down_gradients.weight_gradients;
    result.down_bias_gradients = down_gradients.bias_gradients;
    return result;
}

} // namespace queen::neural
