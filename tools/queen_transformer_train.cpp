#include "queen/neural/model.hpp"

#include <algorithm>
#include <array>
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
        if (token_count == 0U) {
            throw std::runtime_error("QUEEN partition contains no next-token examples");
        }
        return weighted_loss / static_cast<double>(token_count);
    }
};

struct PartitionResult {
    Metrics metrics;
    std::uint64_t next_offset = 0;
    bool completed = false;
};

struct StepOutcome {
    float loss = 0.0F;
    bool continue_training = true;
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

std::uint64_t fingerprint_corpus(const std::filesystem::path& path) {
    // FNV-1a is used only as a lightweight content identity to detect an
    // accidentally changed corpus. It is not a cryptographic hash.
    constexpr std::uint64_t offset_basis = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;
    std::uint64_t hash = offset_basis;
    std::array<char, 1024U * 1024U> buffer{};

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("QUEEN cannot open corpus for fingerprinting");
    }
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = input.gcount();
        for (std::streamsize index = 0; index < count; ++index) {
            hash ^= static_cast<unsigned char>(buffer[static_cast<std::size_t>(index)]);
            hash *= prime;
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("QUEEN failed while fingerprinting corpus");
    }
    return hash;
}

template <typename StepFunction>
PartitionResult process_partition(const std::filesystem::path& corpus_path,
                                   std::uint64_t begin,
                                   std::uint64_t end,
                                   std::uint64_t start_offset,
                                   std::uint32_t context_length,
                                   std::uint32_t batch_size,
                                   StepFunction&& step) {
    if (begin > end || start_offset < begin || start_offset > end ||
        end - begin < 2U) {
        throw std::runtime_error("QUEEN corpus partition or resume cursor is invalid");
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
    PartitionResult result;
    result.next_offset = start_offset;
    std::uint64_t offset = start_offset;
    std::uint64_t pending_tokens = 0U;
    std::uint64_t batch_next_offset = start_offset;
    std::vector<queen::neural::TrainingExample> batch;
    batch.reserve(batch_size);
    bool stop_requested = false;

    const auto flush_batch = [&]() {
        if (batch.empty()) return true;
        const StepOutcome outcome = step(batch, batch_next_offset);
        if (!std::isfinite(outcome.loss)) {
            throw std::runtime_error("QUEEN encountered a non-finite batch loss");
        }
        result.metrics.weighted_loss +=
            static_cast<double>(outcome.loss) * static_cast<double>(pending_tokens);
        result.metrics.token_count += pending_tokens;
        ++result.metrics.step_count;
        batch.clear();
        pending_tokens = 0U;
        if (!outcome.continue_training) stop_requested = true;
        return outcome.continue_training;
    };

    while (offset < end) {
        const std::uint64_t remaining = end - offset;
        const std::uint64_t requested = std::min(window_bytes, remaining);
        if (requested < 2U) {
            offset = end;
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

        std::uint64_t following_offset = offset + context_length;
        if (requested < window_bytes || following_offset >= end ||
            end - following_offset < 2U) {
            following_offset = end;
        }
        offset = following_offset;
        batch_next_offset = offset;
        result.next_offset = offset;

        if (batch.size() == batch_size) {
            (void)flush_batch();
            // The caller's step callback can request a pause after it has
            // atomically checkpointed this complete batch.
            if (stop_requested) break;
        }
    }

    if (!stop_requested) {
        (void)flush_batch();
    }

    result.next_offset = offset;
    result.completed = offset >= end;
    return result;
}

void print_usage() {
    std::cerr
        << "Usage: queen_transformer_train <corpus.txt> <checkpoint.ckpt> [training options...]\n"
        << "   or: queen_transformer_train --separate <train.txt> <validation.txt> <checkpoint.ckpt> [training options...]\n"
        << "Options: [epochs] [learning_rate] [checkpoint_every_steps] [beta1] [beta2] [epsilon] [weight_decay] [mini_batch_size] [max_updates_per_run] [reset_cursor_on_corpus_change]\n"
        << "Separate mode validates only on validation.txt; it is never used for weight updates.\n";
}

} // namespace

int main(int argc, char** argv) {
    const bool separate_partitions = argc > 1 && std::string(argv[1]) == "--separate";
    if ((!separate_partitions && (argc < 3 || argc > 13)) ||
        (separate_partitions && (argc < 5 || argc > 15))) {
        print_usage();
        return 2;
    }

    try {
        const int option_base = separate_partitions ? 5 : 3;
        const std::filesystem::path corpus_path(separate_partitions ? argv[2] : argv[1]);
        const std::filesystem::path validation_path(separate_partitions ? argv[3] : argv[1]);
        const std::filesystem::path checkpoint_path(separate_partitions ? argv[4] : argv[2]);
        const std::uint64_t epochs = argc > option_base ? parse_unsigned(argv[option_base], "epochs") : 1U;
        const float learning_rate = argc > option_base + 1 ? parse_learning_rate(argv[option_base + 1]) : 0.001F;
        const std::uint64_t checkpoint_every_steps =
            argc > option_base + 2 ? parse_unsigned(argv[option_base + 2], "checkpoint_every_steps") : 1000U;

        queen::neural::AdamWConfig optimizer_config;
        if (argc > option_base + 3) optimizer_config.beta1 = parse_optimizer_float(argv[option_base + 3], "beta1", 0.0F, 1.0F, true, false);
        if (argc > option_base + 4) optimizer_config.beta2 = parse_optimizer_float(argv[option_base + 4], "beta2", 0.0F, 1.0F, true, false);
        if (argc > option_base + 5) optimizer_config.epsilon = parse_optimizer_float(argv[option_base + 5], "epsilon", 0.0F, 1.0F, false, true);
        if (argc > option_base + 6) optimizer_config.weight_decay = parse_optimizer_float(argv[option_base + 6], "weight_decay", 0.0F, 1.0F, true, true);
        const std::uint64_t mini_batch_size_arg =
            argc > option_base + 7 ? parse_unsigned(argv[option_base + 7], "mini_batch_size") : 4U;
        if (mini_batch_size_arg == 0U || mini_batch_size_arg > 128U) {
            throw std::invalid_argument("mini_batch_size must be in [1, 128]");
        }
        const auto mini_batch_size =
            static_cast<std::uint32_t>(mini_batch_size_arg);
        const std::uint64_t max_updates_per_run =
            argc > option_base + 8 ? parse_unsigned(argv[option_base + 8], "max_updates_per_run") : 0U;

        bool reset_cursor_on_corpus_change = false;
        if (argc > option_base + 9) {
            const std::string reset_value(argv[option_base + 9]);
            if (reset_value != "true" && reset_value != "false") {
                throw std::invalid_argument(
                    "reset_cursor_on_corpus_change must be true or false");
            }
            reset_cursor_on_corpus_change = reset_value == "true";
        }

        if (epochs == 0U || epochs > 100000U) {
            throw std::invalid_argument("epochs must be in [1, 100000]");
        }
        if (corpus_path.empty() || checkpoint_path.empty()) {
            throw std::invalid_argument("corpus and checkpoint paths must not be empty");
        }

        std::error_code train_error;
        const std::uintmax_t train_raw_size = std::filesystem::file_size(corpus_path, train_error);
        if (train_error || train_raw_size < 2U || train_raw_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max()))
            throw std::runtime_error("QUEEN training corpus is missing, too small, or too large");
        std::uint64_t file_size = static_cast<std::uint64_t>(train_raw_size);
        std::uint64_t validation_size = 0U;
        std::uint64_t training_end = 0U;
        std::uint64_t corpus_fingerprint = fingerprint_corpus(corpus_path);
        if (separate_partitions) {
            std::error_code validation_error;
            const std::uintmax_t validation_raw_size = std::filesystem::file_size(validation_path, validation_error);
            if (validation_error || validation_raw_size < 2U || validation_raw_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max()))
                throw std::runtime_error("QUEEN validation corpus is missing, too small, or too large");
            validation_size = static_cast<std::uint64_t>(validation_raw_size);
            if (validation_size > std::numeric_limits<std::uint64_t>::max() - file_size)
                throw std::overflow_error("QUEEN combined corpus size overflow");
            file_size += validation_size;
            const std::uint64_t validation_fingerprint = fingerprint_corpus(validation_path);
            corpus_fingerprint ^= validation_fingerprint + 0x9e3779b97f4a7c15ULL +
                                  (corpus_fingerprint << 6U) + (corpus_fingerprint >> 2U);
            training_end = static_cast<std::uint64_t>(train_raw_size);
        } else {
            if (file_size < 20U) throw std::runtime_error("QUEEN corpus must contain at least 20 UTF-8 bytes for train/validation split");
            validation_size = std::max<std::uint64_t>(2U, file_size / 10U);
            training_end = file_size - validation_size;
        }

        const bool checkpoint_exists = std::filesystem::exists(checkpoint_path);
        std::unique_ptr<queen::neural::Model> model;
        if (checkpoint_exists) {
            model = std::make_unique<queen::neural::Model>(
                queen::neural::Model::load(checkpoint_path));
        } else {
            model = std::make_unique<queen::neural::Model>(
                queen::neural::ModelConfig{});
        }

        const auto& config = model->config();
        if (config.vocabulary_size != 256U) {
            throw std::runtime_error(
                "QUEEN byte-corpus trainer requires a 256-token byte vocabulary");
        }

        queen::neural::TrainingProgress progress = model->training_progress();
        bool exact_resume = progress.initialized;
        bool cursor_reset_for_new_corpus = false;
        if (exact_resume) {
            const bool corpus_changed =
                progress.corpus_fingerprint != corpus_fingerprint ||
                progress.corpus_bytes != file_size ||
                progress.training_bytes != training_end;
            if (corpus_changed) {
                if (!reset_cursor_on_corpus_change) {
                    throw std::runtime_error(
                        "QUEEN resume rejected: corpus content or train/validation split changed. "
                        "Use the original corpus, set reset_cursor_on_corpus_change=true, "
                        "or choose a new checkpoint path.");
                }
                // Keep learned weights and AdamW moments, but start a new
                // deterministic pass because the previous byte cursor belongs
                // to a different corpus. The old checkpoint artifact remains
                // available in the previous Actions run.
                model->set_training_progress({});
                progress = {};
                exact_resume = false;
                cursor_reset_for_new_corpus = true;
            } else if (progress.context_length != config.context_length ||
                       progress.mini_batch_size != mini_batch_size) {
                throw std::runtime_error(
                    "QUEEN resume rejected: context_length and mini_batch_size must match "
                    "the saved training cursor.");
            }
        }

        if (!exact_resume) {
            progress.initialized = true;
            progress.corpus_fingerprint = corpus_fingerprint;
            progress.corpus_bytes = file_size;
            progress.training_bytes = training_end;
            progress.context_length = config.context_length;
            progress.mini_batch_size = mini_batch_size;
            progress.next_epoch = 0U;
            progress.next_offset = 0U;
            model->set_training_progress(progress);
            // Upgrade legacy v1/v2 checkpoints or create the initial v3 file.
            model->save(checkpoint_path);
        }

        if (epochs > std::numeric_limits<std::uint64_t>::max() - progress.next_epoch) {
            throw std::overflow_error("QUEEN target epoch count overflow");
        }
        const std::uint64_t target_epoch = progress.next_epoch + epochs;

        std::cout << std::fixed << std::setprecision(6)
                  << "QUEEN Transformer Exact Resume Trainer 5.0\n"
                  << "partition_mode=" << (separate_partitions ? "separate_files" : "legacy_tail_split") << '\n'
                  << "optimizer=AdamW\n"
                  << "beta1=" << optimizer_config.beta1 << '\n'
                  << "beta2=" << optimizer_config.beta2 << '\n'
                  << "epsilon=" << std::scientific << optimizer_config.epsilon
                  << std::fixed << '\n'
                  << "weight_decay=" << optimizer_config.weight_decay << '\n'
                  << "optimizer_steps=" << model->optimizer_steps() << '\n'
                  << "mini_batch_size=" << mini_batch_size << '\n'
                  << "corpus_bytes=" << file_size << '\n'
                  << "training_bytes=" << training_end << '\n'
                  << "validation_bytes=" << validation_size << '\n'
                  << "context_length=" << config.context_length << '\n'
                  << "learning_rate=" << learning_rate << '\n'
                  << "epochs_to_run=" << epochs << '\n'
                  << "resume=" << (checkpoint_exists ? "true" : "false") << '\n'
                  << "exact_resume=" << (exact_resume ? "true" : "false") << '\n'
                  << "cursor_reset_for_new_corpus=" << (cursor_reset_for_new_corpus ? "true" : "false") << '\n'
                  << "resume_epoch=" << progress.next_epoch << '\n'
                  << "resume_offset=" << progress.next_offset << '\n'
                  << "starting_training_step=" << model->training_steps() << '\n'
                  << "max_updates_per_run=" << max_updates_per_run << '\n';

        std::uint64_t updates_this_run = 0U;
        bool training_paused = false;

        while (progress.next_epoch < target_epoch) {
            const std::uint64_t epoch_index = progress.next_epoch;
            const std::uint64_t starting_offset = progress.next_offset;
            std::cout << "epoch_start=" << (epoch_index + 1U)
                      << " start_offset=" << starting_offset << '\n';

            const PartitionResult training = process_partition(
                corpus_path, 0U, training_end, starting_offset,
                config.context_length, mini_batch_size,
                [&](const std::vector<queen::neural::TrainingExample>& batch,
                    std::uint64_t batch_next_offset) {
                    const auto result =
                        model->train_batch_adamw(batch, learning_rate, optimizer_config);

                    // Crossing the end of the training partition completes the
                    // epoch. Store the next epoch before committing this batch,
                    // so a crash after the last update cannot replay the epoch.
                    if (batch_next_offset >= training_end) {
                        progress.next_epoch = epoch_index + 1U;
                        progress.next_offset = 0U;
                    } else {
                        progress.next_epoch = epoch_index;
                        progress.next_offset = batch_next_offset;
                    }
                    model->set_training_progress(progress);
                    model->save(checkpoint_path);
                    std::cout << "checkpoint_cursor_epoch=" << progress.next_epoch
                              << " checkpoint_cursor_offset=" << progress.next_offset
                              << '\n';
                    ++updates_this_run;

                    if (checkpoint_every_steps != 0U &&
                        result.training_step % checkpoint_every_steps == 0U) {
                        std::cout << "checkpoint_saved_at_step="
                                  << result.training_step << '\n';
                    }
                    return StepOutcome{
                        result.loss,
                        max_updates_per_run == 0U ||
                            updates_this_run < max_updates_per_run
                    };
                });

            if (!training.completed) {
                training_paused = true;
                break;
            }

            // An empty remainder is possible only when the cursor was saved
            // immediately at an epoch boundary. Normalize it defensively.
            if (progress.next_epoch == epoch_index) {
                progress.next_epoch = epoch_index + 1U;
                progress.next_offset = 0U;
                model->set_training_progress(progress);
                model->save(checkpoint_path);
            }

            const PartitionResult validation = separate_partitions
                ? process_partition(validation_path, 0U, validation_size, 0U,
                    config.context_length, 1U,
                    [&](const std::vector<queen::neural::TrainingExample>& batch, std::uint64_t) {
                        return StepOutcome{model->evaluate_loss(batch.front().token_ids, batch.front().targets), true};
                    })
                : process_partition(corpus_path, training_end, file_size, training_end,
                    config.context_length, 1U,
                    [&](const std::vector<queen::neural::TrainingExample>& batch, std::uint64_t) {
                        return StepOutcome{model->evaluate_loss(batch.front().token_ids, batch.front().targets), true};
                    });

            const double validation_loss = validation.metrics.mean_loss();
            const double validation_perplexity = std::exp(validation_loss);

            std::cout << "epoch=" << (epoch_index + 1U);
            if (training.metrics.token_count != 0U) {
                std::cout << " train_loss_this_run="
                          << training.metrics.mean_loss();
            } else {
                std::cout << " train_loss_this_run=not_available";
            }
            std::cout << " validation_loss=" << validation_loss
                      << " validation_perplexity=" << validation_perplexity
                      << " train_tokens_this_run=" << training.metrics.token_count
                      << " validation_tokens=" << validation.metrics.token_count
                      << " train_steps_this_run=" << training.metrics.step_count
                      << " total_steps=" << model->training_steps()
                      << " next_epoch=" << progress.next_epoch
                      << '\n';

            if (max_updates_per_run != 0U &&
                updates_this_run >= max_updates_per_run &&
                progress.next_epoch < target_epoch) {
                training_paused = true;
                break;
            }
        }

        if (training_paused || progress.next_epoch < target_epoch) {
            std::cout << "training_paused=true\n";
        } else {
            std::cout << "training_complete=true\n";
        }
        std::cout << "checkpoint_saved_after_each_batch=true\n"
                  << "checkpoint=" << checkpoint_path.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "QUEEN Transformer training failed: "
                  << error.what() << '\n';
        return 1;
    }
}
