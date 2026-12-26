#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace queen::tokenizer {

// Reversible baseline tokenizer: one token per UTF-8 byte.
// Token IDs 0..255 represent byte values directly.
// This is a foundation for testing, not the final efficient vocabulary.
class ByteTokenizer final {
public:
    using Token = std::uint16_t;

    [[nodiscard]] std::vector<Token> encode(const std::string& utf8) const;
    [[nodiscard]] std::string decode(const std::vector<Token>& tokens) const;
    [[nodiscard]] static constexpr std::size_t vocabulary_size() noexcept { return 256; }
};

} // namespace queen::tokenizer
