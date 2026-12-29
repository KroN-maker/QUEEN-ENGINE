#include "queen/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace queen::tokenizer {
namespace {

constexpr char kMagic[8] = {'Q', 'N', 'B', 'P', 'E', '0', '1', '\0'};
constexpr std::uint64_t kMaximumModelBytes = 16ULL * 1024ULL * 1024ULL;

std::uint32_t read_u32(const std::vector<unsigned char>& bytes, std::size_t& offset) {
    if (offset > bytes.size() || bytes.size() - offset < 4U) {
        throw std::runtime_error("QUEEN BPE tokenizer file is truncated");
    }
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
        value |= static_cast<std::uint32_t>(bytes[offset++]) << shift;
    }
    return value;
}

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
    return (static_cast<std::uint64_t>(left) << 32U) | right;
}

struct Node {
    std::uint32_t token = 0;
    std::int64_t previous = -1;
    std::int64_t next = -1;
    bool alive = true;
};

struct Candidate {
    std::uint32_t rank = 0;
    std::size_t left = 0;
};

struct CandidateLater {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.rank != b.rank) return a.rank > b.rank;
        return a.left > b.left;
    }
};

} // namespace

BpeTokenizer::BpeTokenizer(const std::filesystem::path& model_path) {
    if (model_path.empty()) {
        throw std::invalid_argument("QUEEN BPE tokenizer path must not be empty");
    }
    std::error_code size_error;
    const auto file_size = std::filesystem::file_size(model_path, size_error);
    if (size_error || file_size < 16U || file_size > kMaximumModelBytes) {
        throw std::runtime_error("QUEEN BPE tokenizer file is missing or has an invalid size");
    }

    std::ifstream input(model_path, std::ios::binary);
    if (!input) throw std::runtime_error("QUEEN cannot open BPE tokenizer model");
    std::vector<unsigned char> bytes(static_cast<std::size_t>(file_size));
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input || input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("QUEEN could not read the complete BPE tokenizer model");
    }
    if (!std::equal(std::begin(kMagic), std::end(kMagic), bytes.begin())) {
        throw std::runtime_error("QUEEN BPE tokenizer magic is invalid");
    }

    // Stable non-cryptographic identity: used to reject mismatched checkpoint/tokenizer pairs.
    fingerprint_ = 14695981039346656037ULL;
    for (const unsigned char byte : bytes) {
        fingerprint_ ^= byte;
        fingerprint_ *= 1099511628211ULL;
    }

    std::size_t offset = 8U;
    vocabulary_size_ = read_u32(bytes, offset);
    const std::uint32_t count = read_u32(bytes, offset);
    if ((vocabulary_size_ != kTargetVocabularySize &&
         vocabulary_size_ != kMaximumVocabularySize) ||
        count > vocabulary_size_ - kBaseVocabularySize ||
        file_size != 16ULL + static_cast<std::uint64_t>(count) * 8ULL) {
        throw std::runtime_error("QUEEN BPE tokenizer header or merge count is invalid");
    }

    merges_.reserve(count);
    token_bytes_.resize(kBaseVocabularySize + count);
    for (std::uint32_t token = 0; token < kBaseVocabularySize; ++token) {
        token_bytes_[token].push_back(static_cast<char>(token));
    }
    for (std::uint32_t rank = 0; rank < count; ++rank) {
        const std::uint32_t left = read_u32(bytes, offset);
        const std::uint32_t right = read_u32(bytes, offset);
        const std::uint32_t new_token = kBaseVocabularySize + rank;
        if (left >= new_token || right >= new_token) {
            throw std::runtime_error("QUEEN BPE merge references a token that does not exist yet");
        }
        if (token_bytes_[left].size() > 1024U * 1024U ||
            token_bytes_[right].size() > 1024U * 1024U ||
            token_bytes_[left].size() > 1024U * 1024U - token_bytes_[right].size()) {
            throw std::runtime_error("QUEEN BPE token exceeds the safety length limit");
        }
        token_bytes_[new_token] = token_bytes_[left] + token_bytes_[right];
        merges_.push_back({left, right});
    }
}

std::vector<std::uint32_t> BpeTokenizer::encode(const std::string& utf8) const {
    if (utf8.empty()) return {};

    std::vector<Node> nodes;
    nodes.reserve(utf8.size());
    for (std::size_t index = 0; index < utf8.size(); ++index) {
        Node node;
        node.token = static_cast<unsigned char>(utf8[index]);
        node.previous = index == 0U ? -1 : static_cast<std::int64_t>(index - 1U);
        node.next = index + 1U == utf8.size()
            ? -1 : static_cast<std::int64_t>(index + 1U);
        nodes.push_back(node);
    }

    std::unordered_map<std::uint64_t, std::uint32_t> ranks;
    ranks.reserve(merges_.size() * 2U + 1U);
    for (std::uint32_t rank = 0; rank < merges_.size(); ++rank) {
        ranks.emplace(pair_key(merges_[rank].left, merges_[rank].right), rank);
    }

    std::priority_queue<Candidate, std::vector<Candidate>, CandidateLater> pending;
    const auto add_candidate = [&](std::int64_t left_index) {
        if (left_index < 0) return;
        const auto left = static_cast<std::size_t>(left_index);
        const auto right_index = nodes[left].next;
        if (right_index < 0) return;
        const auto right = static_cast<std::size_t>(right_index);
        const auto found = ranks.find(pair_key(nodes[left].token, nodes[right].token));
        if (found != ranks.end()) pending.push({found->second, left});
    };

    for (std::size_t index = 0; index + 1U < nodes.size(); ++index) {
        add_candidate(static_cast<std::int64_t>(index));
    }

    while (!pending.empty()) {
        const Candidate candidate = pending.top();
        pending.pop();
        const std::size_t left = candidate.left;
        if (left >= nodes.size() || !nodes[left].alive) continue;
        const std::int64_t right_index = nodes[left].next;
        if (right_index < 0) continue;
        const std::size_t right = static_cast<std::size_t>(right_index);
        if (!nodes[right].alive) continue;

        const Merge& merge = merges_[candidate.rank];
        if (nodes[left].token != merge.left || nodes[right].token != merge.right) {
            continue;
        }

        nodes[left].token = kBaseVocabularySize + candidate.rank;
        nodes[left].next = nodes[right].next;
        if (nodes[right].next >= 0) {
            nodes[static_cast<std::size_t>(nodes[right].next)].previous =
                static_cast<std::int64_t>(left);
        }
        nodes[right].alive = false;
        add_candidate(nodes[left].previous);
        add_candidate(static_cast<std::int64_t>(left));
    }

    std::vector<std::uint32_t> output;
    output.reserve(nodes.size());
    std::int64_t current = 0;
    while (current >= 0) {
        const Node& node = nodes[static_cast<std::size_t>(current)];
        if (node.alive) output.push_back(node.token);
        current = node.next;
    }
    return output;
}

std::string BpeTokenizer::decode(const std::vector<std::uint32_t>& tokens) const {
    std::string output;
    for (const std::uint32_t token : tokens) {
        if (token >= token_bytes_.size()) {
            throw std::out_of_range("QUEEN BPE token ID is outside the active vocabulary");
        }
        if (token_bytes_[token].size() > output.max_size() - output.size()) {
            throw std::length_error("QUEEN decoded text exceeds the string size limit");
        }
        output += token_bytes_[token];
    }
    return output;
}

std::uint32_t BpeTokenizer::vocabulary_size() const noexcept {
    return vocabulary_size_;
}

std::uint32_t BpeTokenizer::active_vocabulary_size() const noexcept {
    return kBaseVocabularySize + static_cast<std::uint32_t>(merges_.size());
}

std::uint32_t BpeTokenizer::merge_count() const noexcept {
    return static_cast<std::uint32_t>(merges_.size());
}

std::uint64_t BpeTokenizer::fingerprint() const noexcept {
    return fingerprint_;
}

} // namespace queen::tokenizer
