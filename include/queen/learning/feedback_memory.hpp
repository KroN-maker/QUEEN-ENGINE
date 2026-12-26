#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace queen::learning {

// Stores explicit user corrections as reusable examples.
// This is retrieval-based learning, not an update to Transformer weights.
struct Correction {
    std::string question;
    std::string previous_answer;
    std::string corrected_answer;
};

class FeedbackMemory final {
public:
    // Adds or replaces a correction for the same normalized question.
    // Empty fields are rejected to avoid storing accidental feedback.
    void learn(Correction correction);

    // Exact normalized-question lookup only; deliberately avoids fuzzy
    // matches that could apply an unrelated correction.
    [[nodiscard]] std::optional<Correction>
    recall(const std::string& question) const;

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] const std::vector<Correction>& corrections() const noexcept;

    // UTF-8 text file, one escaped record per line. Save is deterministic.
    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    std::vector<Correction> corrections_;
};

} // namespace queen::learning
