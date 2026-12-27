#include "queen/neural/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Metrics {
    double weighted_loss = 0.0;
    std::uint64_t token_count = 0;
    std::uint64_t step_count = 0;

    [[nodiscard]] double mean_loss() const {
        if (token_count == 0) {
            throw std::runtime_error("QUEEN corpus partition contains no next-token examples");
        }
        return weighted_loss / static_cast<double>(token_count);
    }
};

std::uint64_t parse_unsigned(const char* text, const char* name) {
    const std::string value(text);
    if (value.empty() || value.front() == '-') {
        throw std::invalid_argument(std::string(name) + " must be a non-negative integer");
    }
    std::size_t parsed = 0;
    const unsigned long long result = std::stoull(value, &parsed, 10);
    if (parsed != value.size()) {
        throw std::invalid_argument(std::string(name) + " is not a valid integer");
    }
    return static_cast<std::uint64_t>(result);
}

float parse_learning_rate(const char* text) {
    const std::string value(text);
    std::size_t parsed = 0;
    const float result = std::stof(value, &parsed);
    if (parsed != value.size() || !std::isfinite(result) ||
        !(result > 0.0F) || result > 1.0F) {
        throw std::invalid_argument("learning_rate must be finite and in (0, 1]");
    }
    return result;
}

float parse_optimizer_float(const char* text,
                            const char* name,
                            float minimum,
                            float maximum,
                            bool minimum_inclusive,
                            bool maximum_inclusive) {
    const std::string value(text);
    std::size_t parsed = 0;
    const float result = std::stof(value, &parsed);
    const bool above_minimum =
        minimum_inclusive ? result >= minimum : result > minimum;
    const bool below_maximum =
        maximum_inclusive ? result <= maximum : result < maximum;
    if (parsed != value.size() || !std::isfinite(result) ||
        !above_minimum || !below_maximum) {
        throw std::invalid_argument(std::string(name) + " is outside its valid range");
    }
    return result;
}

template <typename StepFunction>
Metrics process_partition(const std::filesystem::path& corpus_path,
                          std::uint64_t begin,
                          std::uint64_t end,
                          std::uint32_t context_length,
                          std::uint32_t batch_size,
                          StepFunction&& step) {
    if (begin >= end || end - begin < 2U) {
        throw std::runtime_error("QUEEN train/validation partition needs at least two bytes");
    }
    if (batch_size == 0U || batch_size > 128U) {
        throw std::invalid_argument("QUEEN mini_batch_size must be in [1, 128]");
    }

    std::ifstream input(corpus_path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("QUEEN cannot open corpus: " + corpus_path.string());
    }
    if (end > static_cast<std::uint64_t>(
                  std::numeric_limits<std::streamoff>::max())) {
        throw std::runtime_error("QUEEN corpus is too large for this platform's file offsets");
    }

    const std::uint64_t window_bytes =
        static_cast<std::uint64_t>(context_length) + 1U;
    Metrics metrics;
    std::uint64_t offset = begin;
    std::uint64_t pending_tokens = 0;
    std::vector<queen::neural::TrainingExample> batch;
    batch.reserve(batch_size);

    const auto flush_batch = [&]() {
        if (batch.empty()) return;
        const float loss = step(batch);
        if (!std::isfinite(loss)) {
            throw std::runtime_error("QUEEN encountered a non-finite batch loss");
        }
        metrics.weighted_loss +=
            static_cast<double>(loss) * static_cast<double>(pending_tokens);
        metrics.token_count += pending_tokens;
        ++metrics.step_count;
        batch.clear();
        pending_tokens = 0;
    };

    while (offset < end) {
        const std::uint64_t remaining = end - offset;
        const std::uint64_t requested =
            std::min(window_bytes, remaining);
        if (requested < 2U) {
            break;
        }

        input.clear();
        input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!input) {
            throw std::runtime_error("QUEEN failed to seek within the corpus");
        }

        std::vector<unsigned char> bytes(static_cast<std::size_t>(requested));
        input.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        if (input.gcount() != static_cast<std::streamsize>(bytes.size())) {
            throw std::runtime_error(
                "QUEEN corpus changed or could not be read completely during training");
        }
        if (std::find(bytes.begin(), bytes.end(), 0U) != bytes.end()) {
            throw std::runtime_error(
                "QUEEN corpus contains NUL bytes; prepare plain UTF-8 text first");
        }

        // Each window contains context_length next-byte examples (except the
        // final shorter window). Batches stay bounded by mini_batch_size.
        const std::size_t example_count = bytes.size() - 1U;
        queen::neural::TrainingExample example;
        example.token_ids.resize(example_count);
        example.targets.resize(example_count);
        for (std::size_t index = 0; index < example_count; ++index) {
            example.token_ids[index] = bytes[index];
            example.targets[index] = bytes[index + 1U];
        }

        if (example_count > std::numeric_limits<std::uint64_t>::max() - pending_tokens) {
            throw std::overflow_error("QUEEN pending batch token count overflow");
        }
        pending_tokens += static_cast<std::uint64_t>(example_count);
        batch.push_back(std::move(example));

        if (batch.size() == batch_size) {
            flush_batch();
        }

        if (requested < window_bytes) {
            break;
        }
        offset += static_cast<std::uint64_t>(context_length);
    }

    flush_batch();
    if (metrics.token_count == 0) {
        throw std::runtime_error("QUEEN partition produced no next-token examples");
    }
    return metrics;
}

void print_usage() {
    std::cerr
        << "Usage: queen_transformer_train <corpus.txt> <checkpoint.ckpt> "
           "[epochs] [learning_rate] [checkpoint_every_steps] "
           "[beta1] [beta2] [epsilon] [weight_decay] [mini_batch_size]\n"
        << "Defaults: epochs=1, learning_rate=0.001, checkpoint_every_steps=1000, "
           "beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01, mini_batch_size=4\n"
        << "Uses token-weighted mini-batch AdamW; one optimizer update is applied per batch.\n"
        << "The final 10% of the corpus is held out for validation.\n"
        << "An existing checkpoint restores both model weights and AdamW state.\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 11) {
        print_usage();
        return 2;
    }

    try {
        const std::filesystem::path corpus_path(argv[1]);
        const std::filesystem::path checkpoint_path(argv[2]);
        const std::uint64_t epochs = argc >= 4 ? parse_unsigned(argv[3], "epochs") : 1U;
        const float learning_rate =
            argc >= 5 ? parse_learning_rate(argv[4]) : 0.001F;
        const std::uint64_t checkpoint_every_steps =
            argc >= 6 ? parse_unsigned(argv[5], "checkpoint_every_steps") : 1000U;

        queen::neural::AdamWConfig optimizer_config;
        if (argc >= 7) {
            optimizer_config.beta1 = parse_optimizer_float(
                argv[6], "beta1", 0.0F, 1.0F, true, false);
        }
        if (argc >= 8) {
            optimizer_config.beta2 = parse_optimizer_float(
                argv[7], "beta2", 0.0F, 1.0F, true, false);
        }
        if (argc >= 9) {
            optimizer_config.epsilon = parse_optimizer_float(
                argv[8], "epsilon", 0.0F, 1.0F, false, true);
        }
        if (argc >= 10) {
            optimizer_config.weight_decay = parse_optimizer_float(
                argv[9], "weight_decay", 0.0F, 1.0F, true, true);
        }

        const std::uint64_t mini_batch_size_arg =
            argc >= 11 ? parse_unsigned(argv[10], "mini_batch_size") : 4U;
        if (mini_batch_size_arg == 0U || mini_batch_size_arg > 128U) {
            throw std::invalid_argument("mini_batch_size must be in [1, 128]");
        }
        const auto mini_batch_size =
            static_cast<std::uint32_t>(mini_batch_size_arg);

        if (epochs == 0 || epochs > 100000U) {
            throw std::invalid_argument("epochs must be in [1, 100000]");
        }
        if (corpus_path.empty() || checkpoint_path.empty()) {
            throw std::invalid_argument("corpus and checkpoint paths must not be empty");
        }

        std::error_code file_error;
        const std::uintmax_t raw_size =
            std::filesystem::file_size(corpus_path, file_error);
        if (file_error) {
            throw std::runtime_error("QUEEN cannot inspect corpus: " + file_error.message());
        }
        if (raw_size < 20U) {
            throw std::runtime_error(
                "QUEEN corpus must contain at least 20 UTF-8 bytes for train/validation split");
        }
        if (raw_size > static_cast<std::uintmax_t>(
                           std::numeric_limits<std::streamoff>::max())) {
            throw std::runtime_error("QUEEN corpus is too large for platform file offsets");
        }

        // Keep the last 10% separate. At least two bytes are reserved for
        // validation, while the training partition remains non-empty.
        const std::uint64_t file_size = static_cast<std::uint64_t>(raw_size);
        const std::uint64_t validation_size =
            std::max<std::uint64_t>(2U, file_size / 10U);
        const std::uint64_t training_end = file_size - validation_size;

        std::unique_ptr<queen::neural::Model> model;
        if (std::filesystem::exists(checkpoint_path)) {
            model = std::make_unique<queen::neural::Model>(
                queen::neural::Model::load(checkpoint_path));
            std::cout << "resume=true\n";
        } else {
            model = std::make_unique<queen::neural::Model>(
                queen::neural::ModelConfig{});
            std::cout << "resume=false\n";
        }

        const auto& config = model->config();
        if (config.vocabulary_size != 256U) {
            throw std::runtime_error(
                "QUEEN byte-corpus trainer requires a 256-token byte vocabulary");
        }


        std::cout << std::fixed << std::setprecision(6)
                  << "QUEEN Transformer AdamW Trainer 2.0\n"
                  << "optimizer=AdamW\n"
                  << "beta1=" << optimizer_config.beta1 << '\n'
                  << "beta2=" << optimizer_config.beta2 << '\n'
                  << "epsilon=" << std::scientific << optimizer_config.epsilon
                  << std::fixed << '\n'
                  << "weight_decay=" << optimizer_config.weight_decay << '\n'
                  << "optimizer_steps=" << model->optimizer_steps() << '\n'
                  << "mini_batch_size=" << mini_batch_size << '\n'
                  << "mini_batch_size=" << mini_batch_size << '\n'
                  << "corpus_bytes=" << file_size << '\n'
                  << "training_bytes=" << training_end << '\n'
                  << "validation_bytes=" << validation_size << '\n'
                  << "context_length=" << config.context_length << '\n'
                  << "embedding_dim=" << config.embedding_dim << '\n'
                  << "layers=" << config.layer_count << '\n'
                  << "heads=" << config.attention_head_count << '\n'
                  << "learning_rate=" << learning_rate << '\n'
                  << "epochs_to_run=" << epochs << '\n'
                  << "starting_training_step=" << model->training_steps() << '\n';

        // Write an initial checkpoint before the first training update so a
        // valid model file always exists, even if the run is interrupted.
        model->save(checkpoint_path);

        for (std::uint64_t epoch = 1; epoch <= epochs; ++epoch) {
            const Metrics training = process_partition(
                corpus_path, 0U, training_end, config.context_length,
                mini_batch_size,
                [&](const std::vector<queen::neural::TrainingExample>& batch) {
                    const auto result =
                        model->train_batch_adamw(batch, learning_rate, optimizer_config);

                    if (checkpoint_every_steps != 0U &&
                        result.training_step % checkpoint_every_steps == 0U) {
                        model->save(checkpoint_path);
                        std::cout << "checkpoint_saved_at_step="
                                  << result.training_step << '\n';
                    }
                    return result.loss;
                });

            const Metrics validation = process_partition(
                corpus_path, training_end, file_size, config.context_length,
                1U,
                [&](const std::vector<queen::neural::TrainingExample>& batch) {
                    return model->evaluate_loss(
                        batch.front().token_ids, batch.front().targets);
                });

            // Always save at epoch boundaries, regardless of the interval.
            model->save(checkpoint_path);

            std::cout << "epoch=" << epoch
                      << " train_loss=" << training.mean_loss()
                      << " validation_loss=" << validation.mean_loss()
                      << " train_tokens=" << training.token_count
                      << " validation_tokens=" << validation.token_count
                      << " train_steps=" << training.step_count
                      << " total_steps=" << model->training_steps()
                      << '\n';
        }

        std::cout << "training_complete=true\n"
                  << "checkpoint=" << checkpoint_path.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "QUEEN Transformer training failed: "
                  << error.what() << '\n';
        return 1;
    }
}
