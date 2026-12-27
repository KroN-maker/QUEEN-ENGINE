#include "queen/neural/swiglu.hpp"

#include <cassert>
#include <cmath>

namespace {
using queen::neural::SwiGLUMatrix;

SwiGLUMatrix forward(const SwiGLUMatrix& gate, const SwiGLUMatrix& up) {
    SwiGLUMatrix output = gate;
    for (std::size_t row = 0; row < gate.size(); ++row)
        for (std::size_t col = 0; col < gate[row].size(); ++col) {
            const float x = gate[row][col];
            const float silu = x / (1.0F + std::exp(-x));
            output[row][col] = silu * up[row][col];
        }
    return output;
}

float objective(const SwiGLUMatrix& gate, const SwiGLUMatrix& up,
                const SwiGLUMatrix& upstream) {
    const auto output = forward(gate, up);
    float value = 0.0F;
    for (std::size_t row = 0; row < output.size(); ++row)
        for (std::size_t col = 0; col < output[row].size(); ++col)
            value += output[row][col] * upstream[row][col];
    return value;
}
}

int main() {
    SwiGLUMatrix gate{{0.2F, -0.3F, 0.7F}, {1.1F, -0.4F, 0.25F}};
    SwiGLUMatrix up{{0.4F, -0.8F, 0.3F}, {-0.2F, 0.6F, 0.5F}};
    SwiGLUMatrix upstream{{-0.7F, 0.2F, 0.9F}, {0.3F, -0.5F, 0.4F}};
    const auto gradients = queen::neural::swiglu_backward(gate, up, upstream);

    constexpr float epsilon = 1.0e-3F;
    constexpr float tolerance = 2.0e-3F;
    for (std::size_t row = 0; row < gate.size(); ++row)
        for (std::size_t col = 0; col < gate[row].size(); ++col) {
            auto plus = gate, minus = gate;
            plus[row][col] += epsilon; minus[row][col] -= epsilon;
            const float numeric = (objective(plus, up, upstream) -
                                   objective(minus, up, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric - gradients.gate_gradients[row][col]) < tolerance);

            plus = up; minus = up;
            plus[row][col] += epsilon; minus[row][col] -= epsilon;
            const float numeric_up = (objective(gate, plus, upstream) -
                                      objective(gate, minus, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric_up - gradients.up_gradients[row][col]) < tolerance);
        }
    return 0;
}
