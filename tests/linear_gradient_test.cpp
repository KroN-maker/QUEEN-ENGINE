#include "queen/neural/linear.hpp"

#include <cassert>
#include <cmath>

namespace {
using queen::neural::LinearMatrix;

LinearMatrix forward(const LinearMatrix& inputs, const LinearMatrix& weights,
                     const std::vector<float>& bias) {
    LinearMatrix output(inputs.size(), std::vector<float>(weights.size(), 0.0F));
    for (std::size_t row = 0; row < inputs.size(); ++row)
        for (std::size_t out = 0; out < weights.size(); ++out) {
            output[row][out] = bias[out];
            for (std::size_t in = 0; in < inputs[row].size(); ++in)
                output[row][out] += inputs[row][in] * weights[out][in];
        }
    return output;
}

float objective(const LinearMatrix& inputs, const LinearMatrix& weights,
                const std::vector<float>& bias, const LinearMatrix& upstream) {
    const auto output = forward(inputs, weights, bias);
    float value = 0.0F;
    for (std::size_t row = 0; row < output.size(); ++row)
        for (std::size_t col = 0; col < output[row].size(); ++col)
            value += output[row][col] * upstream[row][col];
    return value;
}
}

int main() {
    LinearMatrix inputs{{0.2F, -0.3F}, {0.7F, 0.1F}};
    LinearMatrix weights{{0.4F, 0.2F}, {-0.5F, 0.8F}, {0.1F, -0.6F}};
    std::vector<float> bias{0.05F, -0.1F, 0.2F};
    LinearMatrix upstream{{0.4F, -0.8F, 0.3F}, {-0.2F, 0.6F, 0.5F}};
    const auto gradients = queen::neural::linear_backward(inputs, weights, upstream);

    constexpr float epsilon = 1.0e-3F;
    constexpr float tolerance = 2.0e-3F;
    for (std::size_t row = 0; row < inputs.size(); ++row)
        for (std::size_t col = 0; col < inputs[row].size(); ++col) {
            auto plus = inputs, minus = inputs;
            plus[row][col] += epsilon; minus[row][col] -= epsilon;
            const float numeric = (objective(plus, weights, bias, upstream) -
                                   objective(minus, weights, bias, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric - gradients.input_gradients[row][col]) < tolerance);
        }

    for (std::size_t row = 0; row < weights.size(); ++row)
        for (std::size_t col = 0; col < weights[row].size(); ++col) {
            auto plus = weights, minus = weights;
            plus[row][col] += epsilon; minus[row][col] -= epsilon;
            const float numeric = (objective(inputs, plus, bias, upstream) -
                                   objective(inputs, minus, bias, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric - gradients.weight_gradients[row][col]) < tolerance);
        }

    for (std::size_t col = 0; col < bias.size(); ++col) {
        auto plus = bias, minus = bias;
        plus[col] += epsilon; minus[col] -= epsilon;
        const float numeric = (objective(inputs, weights, plus, upstream) -
                               objective(inputs, weights, minus, upstream)) / (2.0F * epsilon);
        assert(std::fabs(numeric - gradients.bias_gradients[col]) < tolerance);
    }
    return 0;
}
