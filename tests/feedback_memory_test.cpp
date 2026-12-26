#include "queen/learning/feedback_memory.hpp"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
    using queen::learning::Correction;
    using queen::learning::FeedbackMemory;

    FeedbackMemory memory;
    memory.learn({"Столица Франции?", "Лион", "Париж"});
    assert(memory.size() == 1);

    const auto found = memory.recall("  СТОЛИЦА   ФРАНЦИИ? ");
    assert(found.has_value());
    assert(found->corrected_answer == "Париж");
    assert(!memory.recall("Столица Италии?").has_value());

    // A later correction replaces the earlier example for that question.
    memory.learn({"столица франции?", "Париж", "Париж — столица Франции."});
    assert(memory.size() == 1);
    assert(memory.recall("Столица Франции?")->corrected_answer ==
           "Париж — столица Франции.");

    const std::string path = "queen_feedback_test.dat";
    memory.save(path);
    FeedbackMemory restored;
    restored.load(path);
    std::remove(path.c_str());
    assert(restored.size() == 1);
    assert(restored.recall("СТОЛИЦА ФРАНЦИИ?")->corrected_answer ==
           "Париж — столица Франции.");

    bool rejected_empty = false;
    try {
        memory.learn({"", "wrong", "right"});
    } catch (const std::invalid_argument&) {
        rejected_empty = true;
    }
    assert(rejected_empty);
    return 0;
}
