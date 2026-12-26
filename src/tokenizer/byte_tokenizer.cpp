#include "queen/tokenizer/byte_tokenizer.hpp"

#include <stdexcept>

namespace queen::tokenizer {

std::vector<ByteTokenizer::Token> ByteTokenizer::encode(const std::string& utf8) const {
    std::vector<Token> result;
    result.reserve(utf8.size());
    for (const unsigned char byte : utf8) {
        result.push_back(static_cast<Token>(byte));
    }
    return result;
}

std::string ByteTokenizer::decode(const std::vector<Token>& tokens) const {
    std::string result;
    result.reserve(tokens.size());
    for (const Token token : tokens) {
        if (token > 255) {
            throw std::out_of_range("QUEEN byte token is outside [0, 255]");
        }
        result.push_back(static_cast<char>(token));
    }
    return result;
}

} // namespace queen::tokenizer
