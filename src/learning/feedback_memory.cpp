#include "queen/learning/feedback_memory.hpp"

#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace queen::learning {
namespace {

std::string normalize(const std::string& value) {
    std::string result;
    result.reserve(value.size());
    bool pending_space = false;
    for (std::size_t i = 0; i < value.size();) {
        const auto ch = static_cast<unsigned char>(value[i]);
        if (ch < 0x80U) {
            if (std::isspace(ch)) {
                pending_space = !result.empty();
                ++i;
                continue;
            }
            if (pending_space) result.push_back(' ');
            pending_space = false;
            result.push_back(static_cast<char>(std::tolower(ch)));
            ++i;
            continue;
        }

        // UTF-8 lowercase mapping for Cyrillic А-Я and Ё.
        if (i + 1U < value.size()) {
            const auto next = static_cast<unsigned char>(value[i + 1U]);
            if (ch == 0xD0U && next >= 0x90U && next <= 0xAFU) {
                if (pending_space) result.push_back(' ');
                pending_space = false;
                result.push_back(static_cast<char>(0xD0U + (next >= 0xA0U ? 1U : 0U)));
                result.push_back(static_cast<char>(next + (next >= 0xA0U ? 0xE0U : 0x20U)));
                i += 2U;
                continue;
            }
            if (ch == 0xD0U && next == 0x81U) {
                if (pending_space) result.push_back(' ');
                pending_space = false;
                result.push_back(static_cast<char>(0xD1U));
                result.push_back(static_cast<char>(0x91U));
                i += 2U;
                continue;
            }
        }
        if (pending_space) result.push_back(' ');
        pending_space = false;
        result.push_back(static_cast<char>(ch));
        ++i;
    }
    return result;
}include "queen/learning/feedback_memory.hpp"

#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace queen::learning {
namespace {

std::string normalize(const std::string& value) {
    std::string result;
    result.reserve(value.size());
    bool pending_space = false;
    for (const unsigned char ch : value) {
        if (std::isspace(ch)) {
            pending_space = !result.empty();
            continue;
        }
        if (pending_space) result.push_back(' ');
        pending_space = false;
        result.push_back(static_cast<char>(std::tolower(ch)));
    }
    return result;
}

std::string encode_field(std::string_view value) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size() * 2U);
    for (const unsigned char ch : value) {
        out.push_back(hex[ch >> 4U]);
        out.push_back(hex[ch & 0x0FU]);
    }
    return out;
}

int hex_value(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    return -1;
}

std::string decode_field(std::string_view value) {
    if (value.size() % 2U != 0U)
        throw std::runtime_error("QUEEN feedback file has malformed hex field");
    std::string out;
    out.reserve(value.size() / 2U);
    for (std::size_t i = 0; i < value.size(); i += 2U) {
        const int hi = hex_value(value[i]);
        const int lo = hex_value(value[i + 1U]);
        if (hi < 0 || lo < 0)
            throw std::runtime_error("QUEEN feedback file has invalid hex data");
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

} // namespace

void FeedbackMemory::learn(Correction correction) {
    if (normalize(correction.question).empty() ||
        correction.previous_answer.empty() ||
        correction.corrected_answer.empty()) {
        throw std::invalid_argument("QUEEN correction fields must not be empty");
    }
    const std::string key = normalize(correction.question);
    for (auto& existing : corrections_) {
        if (normalize(existing.question) == key) {
            existing = std::move(correction);
            return;
        }
    }
    corrections_.push_back(std::move(correction));
}

std::optional<Correction>
FeedbackMemory::recall(const std::string& question) const {
    const std::string key = normalize(question);
    if (key.empty()) return std::nullopt;
    for (auto it = corrections_.rbegin(); it != corrections_.rend(); ++it) {
        if (normalize(it->question) == key) return *it;
    }
    return std::nullopt;
}

std::size_t FeedbackMemory::size() const noexcept {
    return corrections_.size();
}

void FeedbackMemory::save(const std::string& path) const {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("QUEEN cannot open feedback file for writing");
    output << "QUEEN_FEEDBACK_V1\n";
    for (const auto& item : corrections_) {
        output << encode_field(item.question) << '\t'
               << encode_field(item.previous_answer) << '\t'
               << encode_field(item.corrected_answer) << '\n';
    }
    if (!output) throw std::runtime_error("QUEEN failed while writing feedback file");
}

void FeedbackMemory::load(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("QUEEN cannot open feedback file for reading");
    std::string header;
    if (!std::getline(input, header) || header != "QUEEN_FEEDBACK_V1")
        throw std::runtime_error("QUEEN feedback file has an unsupported format");

    std::vector<Correction> loaded;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find('\t');
        const auto second = first == std::string::npos
            ? std::string::npos : line.find('\t', first + 1U);
        if (first == std::string::npos || second == std::string::npos ||
            line.find('\t', second + 1U) != std::string::npos) {
            throw std::runtime_error("QUEEN feedback file has a malformed record");
        }
        Correction item{
            decode_field(std::string_view(line).substr(0, first)),
            decode_field(std::string_view(line).substr(first + 1U, second - first - 1U)),
            decode_field(std::string_view(line).substr(second + 1U))
        };
        if (normalize(item.question).empty() || item.previous_answer.empty() ||
            item.corrected_answer.empty()) {
            throw std::runtime_error("QUEEN feedback file contains an empty field");
        }
        loaded.push_back(std::move(item));
    }
    corrections_ = std::move(loaded);
}

} // namespace queen::learning
