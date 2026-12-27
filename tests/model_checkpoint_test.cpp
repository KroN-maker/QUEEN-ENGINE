#include "queen/neural/model.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {

bool same_config(const queen::neural::ModelConfig& left,
                 const queen::neural::ModelConfig& right) {
    return left.vocabulary_size == right.vocabulary_size &&
           left.context_length == right.context_length &&
           left.embedding_dim == right.embedding_dim &&
           left.layer_count == right.layer_count &&
           left.attention_head_count == right.attention_head_count &&
           left.initialization_seed == right.initialization_seed;
}

bool rejects_checkpoint(const std::filesystem::path& path) {
    try {
        (void)queen::neural::Model::load(path);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    using queen::neural::Model;
    using queen::neural::ModelConfig;

    const ModelConfig config{8, 8, 4, 1, 2, 424242};
    Model original(config);
    const std::vector<std::uint32_t> inputs{1, 2, 3, 4, 5};
    const std::vector<std::uint32_t> targets{2, 3, 4, 5, 6};

    for (int step = 0; step < 35; ++step) {
        const auto result = original.train_step(inputs, targets, 0.05F);
        assert(std::isfinite(result.loss));
        assert(std::isfinite(result.gradient_l2_norm));
    }

    const auto expected_logits = original.forward(inputs);
    const float expected_loss = original.evaluate_loss(inputs, targets);
    const auto expected_steps = original.training_steps();

    const queen::neural::TrainingProgress expected_progress{
        true, 0x123456789abcdef0ULL, 1024U, 900U,
        config.context_length, 4U, 3U, 512U
    };
    original.set_training_progress(expected_progress);

    const auto directory = std::filesystem::temp_directory_path();
    const auto checkpoint_path = directory / "queen_transformer_roundtrip.ckpt";
    const auto corrupted_path = directory / "queen_transformer_corrupted.ckpt";
    const auto truncated_path = directory / "queen_transformer_truncated.ckpt";
    std::error_code ignored;
    std::filesystem::remove(checkpoint_path, ignored);
    std::filesystem::remove(corrupted_path, ignored);
    std::filesystem::remove(truncated_path, ignored);

    original.save(checkpoint_path);
    Model restored = Model::load(checkpoint_path);

    assert(same_config(restored.config(), config));
    assert(restored.training_steps() == expected_steps);
    const auto& restored_progress = restored.training_progress();
    assert(restored_progress.initialized);
    assert(restored_progress.corpus_fingerprint == expected_progress.corpus_fingerprint);
    assert(restored_progress.corpus_bytes == expected_progress.corpus_bytes);
    assert(restored_progress.training_bytes == expected_progress.training_bytes);
    assert(restored_progress.context_length == expected_progress.context_length);
    assert(restored_progress.mini_batch_size == expected_progress.mini_batch_size);
    assert(restored_progress.next_epoch == expected_progress.next_epoch);
    assert(restored_progress.next_offset == expected_progress.next_offset);
    assert(restored.forward(inputs) == expected_logits);
    assert(restored.evaluate_loss(inputs, targets) == expected_loss);

    // A resumed update must match an uninterrupted update exactly. This checks
    // that the restored weights and step counter are the same, not just logits.
    const auto uninterrupted = original.train_step(inputs, targets, 0.025F);
    const auto resumed = restored.train_step(inputs, targets, 0.025F);
    assert(uninterrupted.loss == resumed.loss);
    assert(uninterrupted.gradient_l2_norm == resumed.gradient_l2_norm);
    assert(uninterrupted.training_step == resumed.training_step);
    assert(original.forward(inputs) == restored.forward(inputs));

    std::ifstream checkpoint_input(checkpoint_path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(checkpoint_input)),
                            std::istreambuf_iterator<char>());
    assert(bytes.size() > 64U);
    bytes[60] = static_cast<char>(bytes[60] ^ 0x01);
    {
        std::ofstream corrupted(corrupted_path, std::ios::binary | std::ios::trunc);
        corrupted.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        assert(static_cast<bool>(corrupted));
    }
    assert(rejects_checkpoint(corrupted_path));

    {
        std::ofstream truncated(truncated_path, std::ios::binary | std::ios::trunc);
        truncated.write(bytes.data(), 16);
        assert(static_cast<bool>(truncated));
    }
    assert(rejects_checkpoint(truncated_path));

    std::filesystem::remove(checkpoint_path, ignored);
    std::filesystem::remove(corrupted_path, ignored);
    std::filesystem::remove(truncated_path, ignored);
    return 0;
}
