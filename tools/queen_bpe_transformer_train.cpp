#include "queen/neural/model.hpp"
#include "queen/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kTokenMagic[8] = {'Q', 'N', 'T', 'O', 'K', '0', '1', '\0'};

std::uint32_t read_u32(std::ifstream& input) {
    std::array<unsigned char, 4> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), 4);
    if (!input) throw std::runtime_error("QUEEN token stream is truncated");
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

std::uint64_t read_u64(std::ifstream& input) {
    std::array<unsigned char, 8> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), 8);
    if (!input) throw std::runtime_error("QUEEN token stream header is truncated");
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        value |= static_cast<std::uint64_t>(bytes[shift / 8U]) << shift;
    }
    return value;
}

void update_hash(std::uint64_t& hash, unsigned char byte) {
    hash ^= byte;
    hash *= 1099511628211ULL;
}

std::uint64_t hash_file(const std::filesystem::path& path) {
    constexpr std::uint64_t offset_basis = 14695981039346656037ULL;
    std::uint64_t hash = offset_basis;
    std::array<unsigned char, 1024U * 1024U> buffer{};
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("QUEEN cannot open a file for fingerprinting: " + path.string());
    while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()),
                   static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        for (std::streamsize index = 0; index < count; ++index) {
            update_hash(hash, buffer[static_cast<std::size_t>(index)]);
        }
    }
    if (!input.eof()) throw std::runtime_error("QUEEN failed while fingerprinting a file");
    return hash;
}

std::uint64_t combine_hash(std::uint64_t left, std::uint64_t right) {
    left ^= right + 0x9e3779b97f4a7c15ULL + (left << 6U) + (left >> 2U);
    return left;
}

struct TokenStream {
    std::vector<std::uint32_t> ids;
    std::uint32_t active_vocabulary_size = 0;
};

TokenStream load_token_stream(const std::filesystem::path& path) {
    std::error_code size_error;
    const auto file_size = std::filesystem::file_size(path, size_error);
    if (size_error || file_size < 24U ||
        file_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("QUEEN token file is missing or has an invalid size: " + path.string());
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("QUEEN cannot open token stream: " + path.string());

    std::array<char, 8> magic{};
    input.read(magic.data(), 8);
    if (!input || !std::equal(std::begin(kTokenMagic), std::end(kTokenMagic), magic.begin())) {
        throw std::runtime_error("QUEEN token stream magic is invalid");
    }
    const std::uint32_t target_vocabulary = read_u32(input);
    const std::uint32_t active_vocabulary = read_u32(input);
    const std::uint64_t count = read_u64(input);
    if (target_vocabulary != queen::tokenizer::BpeTokenizer::kTargetVocabularySize &&
        target_vocabulary != queen::tokenizer::BpeTokenizer::kMaximumVocabularySize ||
        active_vocabulary < queen::tokenizer::BpeTokenizer::kBaseVocabularySize ||
        active_vocabulary > target_vocabulary ||
        count < 2U ||
        count > (std::numeric_limits<std::uint64_t>::max() - 24U) / 4U ||
        file_size != 24ULL + count * 4ULL ||
        count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("QUEEN token stream header or declared length is invalid");
    }

    TokenStream result;
    result.active_vocabulary_size = active_vocabulary;
    result.ids.resize(static_cast<std::size_t>(count));
    for (auto& id : result.ids) {
        id = read_u32(input);
        if (id >= active_vocabulary) {
            throw std::runtime_error("QUEEN token stream contains an ID outside the active BPE vocabulary");
        }
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("QUEEN token stream contains trailing data");
    }
    return result;
}

std::uint64_t parse_unsigned(const char* raw, const char* name) {
    const std::string text(raw);
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument(std::string(name) + " must be a non-negative integer");
    }
    std::size_t parsed = 0;
    const auto value = std::stoull(text, &parsed, 10);
    if (parsed != text.size()) {
        throw std::invalid_argument(std::string(name) + " is not a valid integer");
    }
    return static_cast<std::uint64_t>(value);
}

float parse_learning_rate(const char* raw) {
    const std::string text(raw);
    std::size_t parsed = 0;
    const float value = std::stof(text, &parsed);
    if (parsed != text.size() || !std::isfinite(value) ||
        !(value > 0.0F) || value > 1.0F) {
        throw std::invalid_argument("learning_rate must be finite and in (0, 1]");
    }
    return value;
}

struct PartitionMetrics {
    double weighted_loss = 0.0;
    std::uint64_t token_count = 0;
    std::uint64_t windows = 0;

    double mean_loss() const {
        if (token_count == 0U) throw std::runtime_error("QUEEN BPE partition has no next-token examples");
        return weighted_loss / static_cast<double>(token_count);
    }
};

PartitionMetrics evaluate_partition(const queen::neural::Model& model,
                                    const std::vector<std::uint32_t>& ids) {
    PartitionMetrics metrics;
    const std::size_t context = model.config().context_length;
    for (std::size_t offset = 0; offset + 1U < ids.size();) {
        const std::size_t remaining = ids.size() - offset;
        const std::size_t end = std::min(ids.size(), offset + context + 1U);
        queen::neural::TrainingExample example;
        example.token_ids.assign(ids.begin() + static_cast<std::ptrdiff_t>(offset),
                                 ids.begin() + static_cast<std::ptrdiff_t>(end - 1U));
        example.targets.assign(ids.begin() + static_cast<std::ptrdiff_t>(offset + 1U),
                               ids.begin() + static_cast<std::ptrdiff_t>(end));
        if (example.token_ids.empty()) break;
        const auto count = static_cast<std::uint64_t>(example.targets.size());
        const float loss = model.evaluate_loss(example.token_ids, example.targets);
        if (!std::isfinite(loss)) throw std::runtime_error("QUEEN BPE validation loss is not finite");
        metrics.weighted_loss += static_cast<double>(loss) * static_cast<double>(count);
        metrics.token_count += count;
        ++metrics.windows;
        if (remaining <= context + 1U) break;
        offset += context;
    }
    return metrics;
}

void print_usage() {
    std::cerr
        << "Usage: queen_bpe_transformer_train <train.qtk> <validation.qtk> "
        << "<tokenizer.bpe> <checkpoint.ckpt> [epochs] [learning_rate] "
        << "[mini_batch_size] [max_updates_per_run] [reset_cursor_on_corpus_change]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 10) {
        print_usage();
        return 2;
    }

    try {
        const std::filesystem::path train_path(argv[1]);
        const std::filesystem::path validation_path(argv[2]);
        const std::filesystem::path tokenizer_path(argv[3]);
        const std::filesystem::path checkpoint_path(argv[4]);
        const std::uint64_t epochs = argc > 5 ? parse_unsigned(argv[5], "epochs") : 1U;
        const float learning_rate = argc > 6 ? parse_learning_rate(argv[6]) : 0.001F;
        const std::uint64_t batch_arg = argc > 7 ? parse_unsigned(argv[7], "mini_batch_size") : 4U;
        const std::uint64_t max_updates = argc > 8 ? parse_unsigned(argv[8], "max_updates_per_run") : 0U;
        bool reset_cursor_on_corpus_change = false;
        if (argc > 9) {
            const std::string reset_value(argv[9]);
            if (reset_value != "true" && reset_value != "false") {
                throw std::invalid_argument("reset_cursor_on_corpus_change must be true or false");
            }
            reset_cursor_on_corpus_change = reset_value == "true";
        }
        if (epochs == 0U || epochs > 100000U) throw std::invalid_argument("epochs must be in [1, 100000]");
        if (batch_arg == 0U || batch_arg > 128U) throw std::invalid_argument("mini_batch_size must be in [1, 128]");

        const queen::tokenizer::BpeTokenizer tokenizer(tokenizer_path);
        TokenStream train = load_token_stream(train_path);
        TokenStream validation = load_token_stream(validation_path);
        if (train.active_vocabulary_size != tokenizer.active_vocabulary_size() ||
            validation.active_vocabulary_size != tokenizer.active_vocabulary_size()) {
            throw std::runtime_error("QUEEN BPE tokenizer and encoded token files do not match");
        }
        if (train.ids.size() < 20U || validation.ids.size() < 2U) {
            throw std::runtime_error("QUEEN BPE train/validation data is too small");
        }

        const std::uint64_t total_tokens =
            static_cast<std::uint64_t>(train.ids.size()) + validation.ids.size();
        if (total_tokens <= train.ids.size()) throw std::overflow_error("QUEEN BPE token count overflow");
        std::uint64_t fingerprint = combine_hash(hash_file(train_path), hash_file(validation_path));
        fingerprint = combine_hash(fingerprint, hash_file(tokenizer_path));

        queen::neural::ModelConfig config;
        config.vocabulary_size = tokenizer.vocabulary_size();
        config.context_length = 128U;
        config.embedding_dim = 64U;
        config.layer_count = 2U;
        config.attention_head_count = 4U;
        config.initialization_seed = tokenizer.fingerprint();

        std::unique_ptr<queen::neural::Model> model;
        const bool checkpoint_exists = std::filesystem::exists(checkpoint_path);
        if (checkpoint_exists) {
            model = std::make_unique<queen::neural::Model>(
                queen::neural::Model::load(checkpoint_path));
            if (model->config().vocabulary_size != config.vocabulary_size ||
                model->config().context_length != config.context_length ||
                model->config().embedding_dim != config.embedding_dim ||
                model->config().layer_count != config.layer_count ||
                model->config().attention_head_count != config.attention_head_count ||
                model->config().initialization_seed != config.initialization_seed) {
                throw std::runtime_error(
                    "QUEEN BPE checkpoint dimensions do not match the selected BPE architecture; "
                    "the legacy byte checkpoint is intentionally not reused");
            }
        } else {
            model = std::make_unique<queen::neural::Model>(config);
        }

        auto progress = model->training_progress();
        if (progress.initialized) {
            const bool corpus_changed =
                progress.corpus_fingerprint != fingerprint ||
                progress.corpus_bytes != total_tokens ||
                progress.training_bytes != train.ids.size();
            if (corpus_changed) {
                if (!reset_cursor_on_corpus_change) {
                    throw std::runtime_error(
                        "QUEEN BPE resume rejected: tokenized corpus or tokenizer changed. "
                        "Use the original inputs, set reset_cursor_on_corpus_change=true, "
                        "or choose a new checkpoint path.");
                }
                // Preserve learned weights and AdamW moments, but restart only
                // the cursor because it belongs to a different token stream.
                model->set_training_progress({});
                progress = {};
            } else if (progress.context_length != config.context_length ||
                       progress.mini_batch_size != batch_arg) {
                throw std::runtime_error(
                    "QUEEN BPE resume rejected: context length and mini-batch size "
                    "must match the saved cursor.");
            }
        }
        if (!progress.initialized) {
            progress.initialized = true;
            progress.corpus_fingerprint = fingerprint;
            progress.corpus_bytes = total_tokens;
            progress.training_bytes = train.ids.size();
            progress.context_length = config.context_length;
            progress.mini_batch_size = batch_arg;
            progress.next_epoch = 0U;
            progress.next_offset = 0U;
            model->set_training_progress(progress);
            model->save(checkpoint_path);
        }

        if (epochs > std::numeric_limits<std::uint64_t>::max() - progress.next_epoch) {
            throw std::overflow_error("QUEEN BPE target epoch count overflow");
        }
        const std::uint64_t target_epoch = progress.next_epoch + epochs;
        const std::uint32_t context = config.context_length;
        const auto batch_size = static_cast<std::size_t>(batch_arg);
        std::uint64_t updates_this_run = 0U;
        bool paused = false;

        std::cout << std::fixed << std::setprecision(6)
                  << "QUEEN BPE Transformer Trainer 1.0\n"
                  << "target_vocabulary_size=" << config.vocabulary_size << '\n'
                  << "active_vocabulary_size=" << tokenizer.active_vocabulary_size() << '\n'
                  << "learned_merges=" << tokenizer.merge_count() << '\n'
                  << "train_tokens=" << train.ids.size() << '\n'
                  << "validation_tokens=" << validation.ids.size() << '\n'
                  << "context_length=" << context << '\n'
                  << "embedding_dim=" << config.embedding_dim << '\n'
                  << "layers=" << config.layer_count << '\n'
                  << "optimizer=AdamW\n"
                  << "resume=" << (checkpoint_exists ? "true" : "false") << '\n'
                  << "resume_epoch=" << progress.next_epoch << '\n'
                  << "resume_offset=" << progress.next_offset << '\n'
                  << "starting_training_step=" << model->training_steps() << '\n';

        while (progress.next_epoch < target_epoch) {
            const std::uint64_t epoch = progress.next_epoch;
            std::size_t offset = static_cast<std::size_t>(progress.next_offset);
            std::vector<queen::neural::TrainingExample> batch;
            batch.reserve(batch_size);
            std::size_t batch_next_offset = offset;

            while (offset + 1U < train.ids.size()) {
                const std::size_t remaining = train.ids.size() - offset;
                const std::size_t end = std::min(train.ids.size(),
                                                 offset + static_cast<std::size_t>(context) + 1U);
                queen::neural::TrainingExample example;
                example.token_ids.assign(
                    train.ids.begin() + static_cast<std::ptrdiff_t>(offset),
                    train.ids.begin() + static_cast<std::ptrdiff_t>(end - 1U));
                example.targets.assign(
                    train.ids.begin() + static_cast<std::ptrdiff_t>(offset + 1U),
                    train.ids.begin() + static_cast<std::ptrdiff_t>(end));
                if (!example.token_ids.empty()) batch.push_back(std::move(example));

                if (remaining <= static_cast<std::size_t>(context) + 1U) {
                    offset = train.ids.size();
                } else {
                    offset += context;
                }
                batch_next_offset = offset;

                if (batch.size() == batch_size || offset >= train.ids.size()) {
                    if (!batch.empty()) {
                        const auto result = model->train_batch_adamw(batch, learning_rate);
                        if (!std::isfinite(result.loss)) {
                            throw std::runtime_error("QUEEN BPE training loss is not finite");
                        }
                        if (batch_next_offset >= train.ids.size()) {
                            progress.next_epoch = epoch + 1U;
                            progress.next_offset = 0U;
                        } else {
                            progress.next_epoch = epoch;
                            progress.next_offset = batch_next_offset;
                        }
                        model->set_training_progress(progress);
                        model->save(checkpoint_path);
                        ++updates_this_run;
                        std::cout << "train_step=" << result.training_step
                                  << " batch_loss=" << result.loss
                                  << " gradient_norm=" << result.gradient_l2_norm
                                  << " next_epoch=" << progress.next_epoch
                                  << " next_token_offset=" << progress.next_offset << '\n';
                        batch.clear();
                    }
                    if (max_updates != 0U && updates_this_run >= max_updates &&
                        progress.next_epoch < target_epoch) {
                        paused = true;
                        break;
                    }
                }
            }

            if (paused) break;
            if (progress.next_epoch == epoch) {
                progress.next_epoch = epoch + 1U;
                progress.next_offset = 0U;
                model->set_training_progress(progress);
                model->save(checkpoint_path);
            }

            const auto validation_metrics = evaluate_partition(*model, validation.ids);
            std::cout << "epoch=" << (epoch + 1U)
                      << " validation_loss=" << validation_metrics.mean_loss()
                      << " validation_perplexity=" << std::exp(validation_metrics.mean_loss())
                      << " validation_tokens=" << validation_metrics.token_count
                      << " total_steps=" << model->training_steps()
                      << " next_epoch=" << progress.next_epoch << '\n';
        }

        std::cout << "training_paused=" << (paused ? "true" : "false") << '\n'
                  << "training_complete=" << ((!paused && progress.next_epoch >= target_epoch) ? "true" : "false") << '\n'
                  << "checkpoint=" << checkpoint_path.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "QUEEN BPE training failed: " << error.what() << '\n';
        return 1;
    }
}
