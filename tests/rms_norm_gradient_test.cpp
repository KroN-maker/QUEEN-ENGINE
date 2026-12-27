#include "queen/neural/rms_norm.hpp"

#include <cassert>
#include <cmath>
#include <vector>

namespace {
using queen::neural::NormMatrix;

NormMatrix forward(const NormMatrix& inputs, const std::vector<float>& scale) {
    constexpr float epsilon = 1.0e-5F;
    NormMatrix output = inputs;
    for (auto& row : output) {
        float mean_square = 0.0F;
        for (float value : row) mean_square += value * value;
        mean_square /= static_cast<float>(row.size());
        const float inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t col = 0; col < row.size(); ++col)
            row[col] *= inverse_rms * scale[col];
    }
    return output;
}

float objective(const NormMatrix& inputs, const std::vector<float>& scale,
                const NormMatrix& upstream) {
    const auto output = forward(inputs, scale);
    float value = 0.0F;
    for (std::size_t row = 0; row < output.size(); ++row)
        for (std::size_t col = 0; col < output[row].size(); ++col)
            value += output[row][col] * upstream[row][col];
    return value;
}
}

int main() {
    NormMatrix inputs{{0.2F, -0.3F, 0.7F}, {1.1F, -0.4F, 0.25F}};
    std::vector<float> scale{0.9F, 1.2F, -0.7F};
    NormMatrix upstream{{0.4F, -0.8F, 0.3F}, {-0.2F, 0.6F, 0.5F}};
    const auto gradients = queen::neural::rms_norm_backward(inputs, scale, upstream);

    constexpr float epsilon = 1.0e-3F;
    constexpr float tolerance = 2.0e-3F;
    for (std::size_t row = 0; row < inputs.size(); ++row) {
        for (std::size_t col = 0; col < scale.size(); ++col) {
            auto plus = inputs;
            auto minus = inputs;
            plus[row][col] += epsilon;
            minus[row][col] -= epsilon;
            const float numeric = (objective(plus, scale, upstream) -
                                   objective(minus, scale, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric - gradients.input_gradients[row][col]) < tolerance);
        }
    }
    for (std::size_t col = 0; col < scale.size(); ++col) {
        auto plus = scale;
        auto minus = scale;
        plus[col] += epsilon;
        minus[col] -= epsilon;
        const float numeric = (objective(inputs, plus, upstream) -
                               objective(inputs, minus, upstream)) / (2.0F * epsilon);
        assert(std::fabs(numeric - gradients.scale_gradients[col]) < tolerance);
    }
    return 0;
}
