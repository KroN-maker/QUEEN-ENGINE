#include "queen/neural/rms_norm.hpp"

#include <cmath>
#include <stdexcept>

namespace queen::neural {

RmsNormGradients rms_norm_backward(
    const NormMatrix& inputs,
    const std::vector<float>& scale,
    const NormMatrix& output_gradients,
    float epsilon) {
    if (inputs.empty() || inputs.size() != output_gradients.size() ||
        scale.empty() || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("QUEEN RMSNorm backward received invalid dimensions or epsilon");
    }

    const std::size_t width = scale.size();
    if (width == 0) {
        throw std::invalid_argument("QUEEN RMSNorm scale must not be empty");
    }
    for (std::size_t row = 0; row < inputs.size(); ++row) {
        if (inputs[row].size() != width || output_gradients[row].size() != width) {
            throw std::invalid_argument("QUEEN RMSNorm rows must match scale width");
        }
    }

    RmsNormGradients result;
    result.input_gradients.assign(inputs.size(), std::vector<float>(width, 0.0F));
    result.scale_gradients.assign(width, 0.0F);

    const float inverse_width = 1.0F / static_cast<float>(width);
    for (std::size_t row = 0; row < inputs.size(); ++row) {
        float mean_square = 0.0F;
        for (float value : inputs[row]) mean_square += value * value;
        mean_square *= inverse_width;
        const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        const float inverse_rms_cubed = inverse_rms * inverse_rms * inverse_rms;

        float projected_gradient = 0.0F;
        for (std::size_t col = 0; col < width; ++col) {
            const float scaled_gradient = output_gradients[row][col] * scale[col];
            projected_gradient += scaled_gradient * inputs[row][col];
            result.scale_gradients[col] +=
                output_gradients[row][col] * inputs[row][col] * inverse_rms;
        }

        for (std::size_t col = 0; col < width; ++col) {
            const float scaled_gradient = output_gradients[row][col] * scale[col];
            result.input_gradients[row][col] =
                inverse_rms * scaled_gradient -
                inverse_width * inverse_rms_cubed *
                    inputs[row][col] * projected_gradient;
        }
    }
    return result;
}

} // namespace queen::neural
