// Third-attempt exam trigger: re-run the saved checkpoint checks without changing model weights.
#include "queen/neural/model.hpp"
#include "queen/neural/sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <cctype>
#include <random>
#include <string_view>
#include <unordered_set>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::string safe_utf8(const std::string& input) {
    std::string out;
    for (std::size_t i = 0; i < input.size();) {
        const auto c = static_cast<unsigned char>(input[i]);
        if (c >= 0x20 && c <= 0x7e) { out.push_back(static_cast<char>(c)); ++i; continue; }
        if (c < 0x80) {
            if (c == '\n' || c == '\r' || c == '\t') out.push_back(static_cast<char>(c));
            else { std::ostringstream s; s << "\\x" << std::hex << std::setw(2) << std::setfill('0') << unsigned(c); out += s.str(); }
            ++i; continue;
        }
        std::size_t n = c >= 0xc2 && c <= 0xdf ? 2 : c >= 0xe0 && c <= 0xef ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 0;
        bool valid = n && i + n <= input.size();
        if (valid) for (std::size_t j = 1; j < n; ++j) {
            auto d = static_cast<unsigned char>(input[i+j]);
            if (d < 0x80 || d > 0xbf) valid = false;
        }
        if (valid) {
            auto d = n > 1 ? static_cast<unsigned char>(input[i+1]) : 0;
            if ((c == 0xe0 && d < 0xa0) || (c == 0xed && d > 0x9f) ||
                (c == 0xf0 && d < 0x90) || (c == 0xf4 && d > 0x8f)) valid = false;
        }
        if (valid) { out.append(input, i, n); i += n; }
        else { std::ostringstream s; s << "\\x" << std::hex << std::setw(2) << std::setfill('0') << unsigned(c); out += s.str(); ++i; }
    }
    return out;
}

double repeated_ngram_ratio(const std::string& value, std::size_t ngram_size = 5) {
    if (ngram_size == 0 || value.size() < ngram_size) return 0.0;
    std::unordered_set<std::string_view> seen;
    const std::size_t windows = value.size() - ngram_size + 1;
    std::size_t repeated = 0;
    for (std::size_t index = 0; index < windows; ++index) {
        const std::string_view ngram(value.data() + index, ngram_size);
        if (!seen.insert(ngram).second) ++repeated;
    }
    return static_cast<double>(repeated) / static_cast<double>(windows);
}

std::size_t first_non_whitespace(const std::string& value) {
    std::size_t index = 0;
    while (index < value.size() &&
           std::isspace(static_cast<unsigned char>(value[index])) != 0) {
        ++index;
    }
    return index;
}

std::string generate(const queen::neural::Model& model, const std::string& prompt,
                     std::size_t count, std::uint64_t seed) {
    std::vector<std::uint32_t> context;
    context.reserve(model.config().context_length);
    for (unsigned char c : prompt) context.push_back(c);
    std::string result;
    std::mt19937_64 random(seed);
    const queen::neural::SamplingConfig sampling_config{0.8F, 24U, 5U};
    for (std::size_t step = 0; step < count; ++step) {
        if (context.empty()) break;
        const auto logits = model.forward(context);
        if (logits.empty() || logits.back().empty()) throw std::runtime_error("empty model logits");
        const auto next = queen::neural::sample_next_token(
            logits.back(), context, random, sampling_config);
        result.push_back(static_cast<char>(next));
        context.push_back(next);
        if (context.size() > model.config().context_length) context.erase(context.begin());
    }
    return result;
}
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: queen_model_exam <checkpoint.ckpt>\n";
        return 2;
    }
    try {
        const auto path = std::filesystem::path(argv[1]);
        if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("checkpoint file missing");
        auto model = queen::neural::Model::load(path);
        const auto& cfg = model.config();
        std::cout << "CHECK_1_LOAD=PASS\n"
                  << "checkpoint_bytes=" << std::filesystem::file_size(path) << '\n'
                  << "vocabulary_size=" << cfg.vocabulary_size << '\n'
                  << "context_length=" << cfg.context_length << '\n'
                  << "embedding_dim=" << cfg.embedding_dim << '\n'
                  << "layers=" << cfg.layer_count << '\n'
                  << "attention_heads=" << cfg.attention_head_count << '\n'
                  << "training_steps=" << model.training_steps() << '\n'
                  << "optimizer_steps=" << model.optimizer_steps() << '\n'
                  << "cursor_initialized=" << (model.training_progress().initialized ? "true" : "false") << '\n'
                  << "cursor_epoch=" << model.training_progress().next_epoch << '\n'
                  << "cursor_offset=" << model.training_progress().next_offset << '\n';

        const struct Case { const char* label; const char* prompt; std::size_t bytes; } cases[] = {
            {"CHECK_2_FREE_GENERATION", "Once upon a time", 96},
            {"CHECK_3_SENTENCE_COMPLETION", "Привет! Меня зовут", 80},
            {"CHECK_4_MATH", "Сколько будет 2 + 2? Ответ:", 48},
            {"CHECK_5_QUESTION_ANSWER", "Что такое искусственный интеллект? Ответ:", 96},
            {"CHECK_6_CONTEXT_RETENTION", "Факт: Аня любит синий цвет. Ответь одним словом. Цвет Ани:", 24}
        };
        for (const auto& test : cases) {
            const auto generated = generate(model, test.prompt, test.bytes, 1000U + static_cast<std::uint64_t>(&test - cases));
            std::cout << test.label << "=DONE\n"
                      << "prompt=" << test.prompt << '\n'
                      << "completion=" << safe_utf8(generated) << '\n'
                      << "repeated_5gram_ratio=" << std::fixed << std::setprecision(3)
                      << repeated_ngram_ratio(generated) << '\n';
            if (std::string(test.label) == "CHECK_4_MATH") {
                const auto answer_start = first_non_whitespace(generated);
                const bool exact_prefix = answer_start < generated.size() &&
                                           generated[answer_start] == '4';
                std::cout << "math_expected_answer_4="
                          << (exact_prefix ? "PASS" : "FAIL") << '\n';
            }
            if (std::string(test.label) == "CHECK_6_CONTEXT_RETENTION") {
                const auto answer_start = first_non_whitespace(generated);
                const std::string_view answer(generated.data() + answer_start,
                                              generated.size() - answer_start);
                std::cout << "context_expected_answer_blue="
                          << (answer.starts_with("синий") ? "PASS" : "FAIL") << '\n';
            }
            std::cout << "---\n";
        }
        std::cout << "EXAM_FINISHED=true\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXAM_ERROR: " << e.what() << '\n';
        return 1;
    }
}
