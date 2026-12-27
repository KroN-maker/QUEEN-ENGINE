#include "queen/neural/residual.hpp"

#include <cassert>
#include <cmath>

namespace {
using queen::neural::ResidualMatrix;

ResidualMatrix forward(const ResidualMatrix& skip, const ResidualMatrix& branch) {
    ResidualMatrix output = skip;
    for (std::size_t row = 0; row < output.size(); ++row)
        for (std::size_t col = 0; col < output[row].size(); ++col)
            output[row][col] += branch[row][col];
    return output;
}

float objective(const ResidualMatrix& skip, const ResidualMatrix& branch,
                const ResidualMatrix& upstream) {
    const auto output = forward(skip, branch);
    float value = 0.0F;
    for (std::size_t row = 0; row < output.size(); ++row)
        for (std::size_t col = 0; col < output[row].size(); ++col)
            value += output[row][col] * upstream[row][col];
    return value;
}
}

int main() {
    ResidualMatrix skip{{0.2F, -0.3F, 0.7F}, {1.1F, -0.4F, 0.25F}};
    ResidualMatrix branch{{0.4F, -0.8F, 0.3F}, {-0.2F, 0.6F, 0.5F}};
    ResidualMatrix upstream{{-0.7F, 0.2F, 0.9F}, {0.3F, -0.5F, 0.4F}};
    const auto gradients =
        queen::neural::residual_add_backward(skip, branch, upstream);

    constexpr float epsilon = 1.0e-3F;
    constexpr float tolerance = 2.0e-4F;
    for (std::size_t row = 0; row < skip.size(); ++row)
        for (std::size_t col = 0; col < skip[row].size(); ++col) {
            auto plus = skip, minus = skip;
            plus[row][col] += epsilon;
            minus[row][col] -= epsilon;
            const float numeric_skip =
                (objective(plus, branch, upstream) -
                 objective(minus, branch, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric_skip -
                             gradients.skip_gradients[row][col]) < tolerance);

            plus = branch;
            minus = branch;
            plus[row][col] += epsilon;
            minus[row][col] -= epsilon;
            const float numeric_branch =
                (objective(skip, plus, upstream) -
                 objective(skip, minus, upstream)) / (2.0F * epsilon);
            assert(std::fabs(numeric_branch -
                             gradients.branch_gradients[row][col]) < tolerance);
        }
    return 0;
}
