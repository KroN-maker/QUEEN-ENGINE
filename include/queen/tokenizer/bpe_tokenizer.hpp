#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace queen::tokenizer {

// Reversible byte-fallback BPE tokenizer. IDs 0..255 are UTF-8 bytes;
// IDs 256..N are learned merge products from the tokenizer model.
class BpeTokenizer final {
public:
    static constexpr std::uint32_t kBaseVocabularySize = 256U;
    static constexpr std::uint32_t kTargetVocabularySize = 8192U;
    static constexpr std::uint32_t kMaximumVocabularySize = 16384U;
    static constexpr std::uint32_t kMaximumVocabularySize = 16384U;

    explicit BpeTokenizer(const std::filesystem::path& model_path);

    [[nodiscard]] std::vector<std::uint32_t> encode(const std::string& utf8) const;
    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& tokens) const;
    [[nodiscard]] std::uint32_t vocabulary_size() const noexcept;
    [[nodiscard]] std::uint32_t active_vocabulary_size() const noexcept;
    [[nodiscard]] std::uint32_t merge_count() const noexcept;
    // Stable FNV-1a identity of the complete tokenizer file for checkpoint pairing.
    [[nodiscard]] std::uint64_t fingerprint() const noexcept;

private:
    struct Merge {
        std::uint32_t left = 0;
        std::uint32_t right = 0;
    };

    std::uint32_t vocabulary_size_ = kTargetVocabularySize;
    std::vector<Merge> merges_;
    std::vector<std::string> token_bytes_;
    std::uint64_t fingerprint_ = 0;
};

} // namespace queen::tokenizer
