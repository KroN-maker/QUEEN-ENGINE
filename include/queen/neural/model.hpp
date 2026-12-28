#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace queen::neural {

struct ModelConfig {
    std::uint32_t vocabulary_size = 256;
    std::uint32_t context_length = 128;
    std::uint32_t embedding_dim = 64;
    std::uint32_t layer_count = 2;
    std::uint32_t attention_head_count = 4;
    std::uint64_t initialization_seed = 1;
};

struct ModelTrainingResult {
    float loss = 0.0F;
    float gradient_l2_norm = 0.0F;
    std::uint64_t training_step = 0;
};

// AdamW hyperparameters. The learning rate is supplied per training step so
// callers can change schedules without discarding the optimizer moments.
struct AdamWConfig {
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float epsilon = 1.0e-8F;
    float weight_decay = 0.01F;
};

// One independent next-token training window. Batch gradients are weighted
// by the number of target tokens in each example before the single update.
struct TrainingExample {
    std::vector<std::uint32_t> token_ids;
    std::vector<std::uint32_t> targets;
};

// Exact trainer cursor stored atomically with weights and optimizer moments.
// The fingerprint is a non-cryptographic FNV-1a content identity for detecting
// accidental corpus changes, not a security or licensing guarantee.
struct TrainingProgress {
    bool initialized = false;
    std::uint64_t corpus_fingerprint = 0;
    std::uint64_t corpus_bytes = 0;
    std::uint64_t training_bytes = 0;
    std::uint64_t context_length = 0;
    std::uint64_t mini_batch_size = 0;
    std::uint64_t next_epoch = 0;
    std::uint64_t next_offset = 0;
};

// Decoder-only Transformer with a full next-token training path.
// Parameters start from a reproducible random initialization; useful language
// behavior requires training on a suitable, sufficiently large corpus.
class Model final {
public:
    explicit Model(ModelConfig config);
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;

    [[nodiscard]] const ModelConfig& config() const noexcept;

    // Returns one vocabulary-logit vector per input token.
    [[nodiscard]] std::vector<std::vector<float>>
    forward(const std::vector<std::uint32_t>& token_ids) const;

    // Computes only the last position's vocabulary logits for autoregressive generation.
    // Avoids projecting every context position across the full vocabulary at each token step.
    [[nodiscard]] std::vector<float>
    forward_last_logits(const std::vector<std::uint32_t>& token_ids) const;

    // targets[i] is the desired token predicted at input position i.
    [[nodiscard]] float evaluate_loss(
        const std::vector<std::uint32_t>& token_ids,
        const std::vector<std::uint32_t>& targets) const;

    // Runs full-model backpropagation and one SGD update. Global gradient
    // clipping at norm 1.0 is applied before updating all model parameters.
    [[nodiscard]] ModelTrainingResult train_step(
        const std::vector<std::uint32_t>& token_ids,
        const std::vector<std::uint32_t>& targets,
        float learning_rate);

    // Runs full-model backpropagation and one decoupled AdamW update. Gradients
    // are globally clipped at norm 1.0 before moment accumulation. Optimizer
    // moments and hyperparameters are included in versioned model checkpoints.
    [[nodiscard]] ModelTrainingResult train_step_adamw(
        const std::vector<std::uint32_t>& token_ids,
        const std::vector<std::uint32_t>& targets,
        float learning_rate,
        const AdamWConfig& optimizer_config = {});

    // Accumulates token-weighted gradients for independent windows, applies
    // global clipping once to the averaged batch gradient, and performs one
    // AdamW update for the complete batch.
    [[nodiscard]] ModelTrainingResult train_batch_adamw(
        const std::vector<TrainingExample>& examples,
        float learning_rate,
        const AdamWConfig& optimizer_config = {});

    // Saves model configuration, every trainable Transformer parameter,
    // the completed training-step count, and AdamW optimizer state when active.
    // The loader remains compatible with legacy checkpoint versions 1 and 2.
    // Writes to a temporary file before installing the completed checkpoint.
    void save(const std::filesystem::path& path) const;

    // Trainer cursor is part of checkpoint v3 so model/optimizer/cursor commit
    // in one atomic file replacement. Legacy v1/v2 checkpoints load without it.
    [[nodiscard]] const TrainingProgress& training_progress() const noexcept;
    void set_training_progress(const TrainingProgress& progress);

    // Loads a complete checkpoint. Invalid versions, shapes, non-finite
    // values, truncated files, trailing bytes, and checksum mismatches fail.
    [[nodiscard]] static Model load(const std::filesystem::path& path);

    [[nodiscard]] std::uint64_t training_steps() const noexcept;
    [[nodiscard]] std::uint64_t optimizer_steps() const noexcept;

private:
    [[nodiscard]] ModelTrainingResult train_step_impl(
        const std::vector<std::uint32_t>& token_ids,
        const std::vector<std::uint32_t>& targets,
        float learning_rate,
        bool use_adamw,
        const AdamWConfig& optimizer_config);
    [[nodiscard]] ModelTrainingResult train_batch_impl(
        const std::vector<TrainingExample>& examples,
        float learning_rate,
        bool use_adamw,
        const AdamWConfig& optimizer_config);
    struct Impl;
    ModelConfig config_;
    std::unique_ptr<Impl> impl_;
};

} // namespace queen::neural
