#include "queen/neural/bigram_model.hpp"
#include "queen/tokenizer/byte_tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Usage: queen_train <corpus.txt> <checkpoint> [epochs] [learning_rate]\n";
        return 2;
    }

    try {
        const std::size_t epochs = argc >= 4
            ? static_cast<std::size_t>(std::stoull(argv[3])) : 20U;
        const float learning_rate = argc >= 5 ? std::stof(argv[4]) : 0.1F;

        std::ifstream input(argv[1], std::ios::binary);
        if (!input) {
            std::cerr << "QUEEN: cannot open corpus: " << argv[1] << '\n';
            return 2;
        }
        const std::string corpus((std::istreambuf_iterator<char>(input)),
                                 std::istreambuf_iterator<char>());
        queen::tokenizer::ByteTokenizer tokenizer;
        const auto bytes = tokenizer.encode(corpus);
        std::vector<std::uint32_t> tokens;
        tokens.reserve(bytes.size());
        for (const auto token : bytes) tokens.push_back(token);
        if (tokens.size() < 4U) {
            std::cerr << "QUEEN: corpus must contain at least four UTF-8 bytes\n";
            return 2;
        }

        // Keep a final contiguous slice out of training for a simple holdout check.
        const std::size_t split = std::clamp(tokens.size() * 9U / 10U,
                                             std::size_t{2}, tokens.size() - 1U);
        const std::vector<std::uint32_t> training(
            tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(split));
        const std::vector<std::uint32_t> validation(
            tokens.begin() + static_cast<std::ptrdiff_t>(split - 1U), tokens.end());

        queen::neural::BigramLanguageModel model(256);
        const float initial_training_loss = model.evaluate_loss(training);
        const float initial_validation_loss = model.evaluate_loss(validation);
        const auto history = model.train(training, epochs, learning_rate);
        const float final_training_loss = model.evaluate_loss(training);
        const float final_validation_loss = model.evaluate_loss(validation);
        model.save(argv[2]);

        std::cout << "QUEEN byte-bigram training complete\n"
                  << "training_bytes=" << training.size() << '\n'
                  << "validation_bytes=" << validation.size() << '\n'
                  << "epochs=" << history.size() << '\n'
                  << "training_steps=" << model.training_steps() << '\n'
                  << "train_loss_before=" << initial_training_loss << '\n'
                  << "train_loss_after=" << final_training_loss << '\n'
                  << "validation_loss_before=" << initial_validation_loss << '\n'
                  << "validation_loss_after=" << final_validation_loss << '\n'
                  << "checkpoint=" << argv[2] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "QUEEN training failed: " << error.what() << '\n';
        return 1;
    }
}
