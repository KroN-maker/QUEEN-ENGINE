#include "queen/neural/model.hpp"
#include "queen/neural/sampling.hpp"
#include "queen/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string generate(const queen::neural::Model& model,
                     const queen::tokenizer::BpeTokenizer& tokenizer,
                     const std::string& prompt,
                     std::size_t count,
                     std::uint64_t seed) {
    std::vector<std::uint32_t> context = tokenizer.encode(prompt);
    std::vector<std::uint32_t> generated;
    context.reserve(model.config().context_length);
    generated.reserve(count);
    std::mt19937_64 random(seed);
    const queen::neural::SamplingConfig sampling{0.8F, 40U, 4U};

    for (std::size_t step = 0; step < count; ++step) {
        if (context.empty()) break;
        const auto logits = model.forward_last_logits(context);
        if (logits.size() != model.config().vocabulary_size) {
            throw std::runtime_error("QUEEN BPE generation received invalid model logits");
        }
        std::vector<float> active_logits(
            logits.begin(),
            logits.begin() + tokenizer.active_vocabulary_size());
        const std::uint32_t next = queen::neural::sample_next_token(
            active_logits, context, random, sampling);
        generated.push_back(next);
        context.push_back(next);
        if (context.size() > model.config().context_length) {
            context.erase(context.begin());
        }
    }
    return tokenizer.decode(generated);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: queen_bpe_model_exam <checkpoint.ckpt> <tokenizer.bpe>\n";
        return 2;
    }
    try {
        const std::filesystem::path checkpoint_path(argv[1]);
        if (!std::filesystem::is_regular_file(checkpoint_path)) {
            throw std::runtime_error("QUEEN BPE checkpoint file is missing");
        }
        const queen::tokenizer::BpeTokenizer tokenizer(argv[2]);
        auto model = queen::neural::Model::load(checkpoint_path);
        if (model.config().vocabulary_size != tokenizer.vocabulary_size() ||
            (tokenizer.vocabulary_size() != queen::tokenizer::BpeTokenizer::kTargetVocabularySize &&
             tokenizer.vocabulary_size() != queen::tokenizer::BpeTokenizer::kMaximumVocabularySize) ||
            model.config().initialization_seed != tokenizer.fingerprint()) {
            throw std::runtime_error("QUEEN BPE checkpoint does not match this tokenizer file");
        }

        const std::string russian = "Привет, QUEEN! Проверка русского языка.";
        const std::string english = "Hello, QUEEN! English tokenizer test.";
        const bool russian_round_trip = tokenizer.decode(tokenizer.encode(russian)) == russian;
        const bool english_round_trip = tokenizer.decode(tokenizer.encode(english)) == english;
        if (!russian_round_trip || !english_round_trip) {
            throw std::runtime_error("QUEEN BPE tokenizer failed UTF-8 round-trip validation");
        }

        std::cout << "QUEEN BPE Saved Model Exam 1.0\n"
                  << "CHECK_1_LOAD=PASS\n"
                  << "checkpoint_bytes=" << std::filesystem::file_size(checkpoint_path) << '\n'
                  << "target_vocabulary_size=" << tokenizer.vocabulary_size() << '\n'
                  << "active_vocabulary_size=" << tokenizer.active_vocabulary_size() << '\n'
                  << "learned_merges=" << tokenizer.merge_count() << '\n'
                  << "context_length=" << model.config().context_length << '\n'
                  << "embedding_dim=" << model.config().embedding_dim << '\n'
                  << "layers=" << model.config().layer_count << '\n'
                  << "training_steps=" << model.training_steps() << '\n'
                  << "optimizer_steps=" << model.optimizer_steps() << '\n'
                  << "CHECK_2_RUSSIAN_UTF8_ROUND_TRIP=" << (russian_round_trip ? "PASS" : "FAIL") << '\n'
                  << "CHECK_3_ENGLISH_UTF8_ROUND_TRIP=" << (english_round_trip ? "PASS" : "FAIL") << '\n';

        const struct Case {
            const char* label;
            const char* prompt;
            std::size_t tokens;
        } cases[] = {
            {"CHECK_4_FREE_GENERATION", "Once upon a time", 64U},
            {"CHECK_5_RUSSIAN_COMPLETION", "Привет! Меня зовут", 48U},
            {"CHECK_6_MATH_PROMPT", "Сколько будет 2 + 2? Ответ:", 24U},
            {"CHECK_7_QUESTION_PROMPT", "Что такое artificial intelligence?", 48U}
        };
        std::uint64_t seed = 8192U;
        for (const auto& test : cases) {
            const std::string completion =
                generate(model, tokenizer, test.prompt, test.tokens, seed++);
            std::cout << test.label << "=DONE\n"
                      << "prompt=" << test.prompt << '\n'
                      << "completion=" << completion << "\n---\n";
        }
        std::cout << "EXAM_FINISHED=true\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "BPE_EXAM_ERROR: " << error.what() << '\n';
        return 1;
    }
}
