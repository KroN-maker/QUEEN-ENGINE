#include "queen/core/engine.hpp"

#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    queen::core::Engine engine;
    const std::string input = "QUEEN — привет 👑";
    const auto tokens = engine.tokenizer().encode(input);
    assert(engine.tokenizer().decode(tokens) == input);
    assert(engine.model().config().vocabulary_size == 256);

    bool rejected_invalid_config = false;
    try {
        queen::neural::Model invalid({256, 128, 63, 2, 4, 1});
    } catch (const std::invalid_argument&) {
        rejected_invalid_config = true;
    }
    assert(rejected_invalid_config);
    return 0;
}
