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

std::uint64_t checksum(const std::vector<char>& bytes, std::size_t count) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t index = 0; index < count; ++index) {
        hash ^= static_cast<unsigned char>(bytes[index]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

void write_u64_le(std::vector<char>& bytes, std::size_t offset,
                  std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        bytes[offset + shift / 8U] =
            static_cast<char>((value >> shift) & 0xffU);
    }
}

} // namespace

int main() {
    using queen::neural::AdamWConfig;
    using queen::neural::Model;
    using queen::neural::ModelConfig;

    const ModelConfig model_config{8, 8, 4, 1, 2, 424242};
    const std::vector<std::uint32_t> inputs{1, 2, 3, 4, 5};
    const std::vector<std::uint32_t> targets{2, 3, 4, 5, 6};
    const AdamWConfig optimizer_config{0.9F, 0.999F, 1.0e-8F, 0.01F};

    Model original(model_config);
    const float initial_loss = original.evaluate_loss(inputs, targets);
    const auto initial_logits = original.forward(inputs);

    for (int step = 0; step < 100; ++step) {
        const auto result =
            original.train_step_adamw(inputs, targets, 0.01F, optimizer_config);
        assert(std::isfinite(result.loss));
        assert(std::isfinite(result.gradient_l2_norm));
        assert(result.gradient_l2_norm > 0.0F);
        assert(result.training_step == static_cast<std::uint64_t>(step + 1));
    }

    assert(original.training_steps() == 100U);
    assert(original.optimizer_steps() == 100U);
    assert(std::isfinite(original.evaluate_loss(inputs, targets)));
    assert(original.evaluate_loss(inputs, targets) < initial_loss);
    assert(original.forward(inputs) != initial_logits);

    const auto directory = std::filesystem::temp_directory_path();
    const auto checkpoint_path = directory / "queen_adamw_roundtrip.ckpt";
    const auto legacy_path = directory / "queen_adamw_legacy_v1.ckpt";
    const auto mismatch_path = directory / "queen_adamw_mismatch.ckpt";
    std::error_code ignored;
    std::filesystem::remove(checkpoint_path, ignored);
    std::filesystem::remove(legacy_path, ignored);
    std::filesystem::remove(mismatch_path, ignored);

    original.save(checkpoint_path);
    Model restored = Model::load(checkpoint_path);
    assert(restored.training_steps() == original.training_steps());
    assert(restored.optimizer_steps() == original.optimizer_steps());
    assert(restored.forward(inputs) == original.forward(inputs));
    assert(restored.evaluate_loss(inputs, targets) ==
           original.evaluate_loss(inputs, targets));

    // The next update must be bit-for-bit identical after restoring both
    // AdamW moment vectors and the optimizer step counter.
    const auto uninterrupted =
        original.train_step_adamw(inputs, targets, 0.005F, optimizer_config);
    const auto resumed =
        restored.train_step_adamw(inputs, targets, 0.005F, optimizer_config);
    assert(uninterrupted.loss == resumed.loss);
    assert(uninterrupted.gradient_l2_norm == resumed.gradient_l2_norm);
    assert(uninterrupted.training_step == resumed.training_step);
    assert(original.optimizer_steps() == restored.optimizer_steps());
    assert(original.forward(inputs) == restored.forward(inputs));

    // A resumed optimizer cannot silently change beta/epsilon/weight-decay
    // while continuing with moments produced under a different configuration.
    AdamWConfig incompatible = optimizer_config;
    incompatible.beta2 = 0.98F;
    bool rejected_changed_config = false;
    try {
        (void)restored.train_step_adamw(inputs, targets, 0.005F, incompatible);
    } catch (const std::invalid_argument&) {
        rejected_changed_config = true;
    }
    assert(rejected_changed_config);

    // Checkpoint v1 had no optimizer section. Verify that v2 still loads it.
    Model legacy_source(model_config);
    legacy_source.save(checkpoint_path);
    std::ifstream input(checkpoint_path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
    assert(bytes.size() > 68U);
    const std::size_t state_flag_offset = bytes.size() - 8U - 4U;
    bytes.erase(bytes.begin() + static_cast<std::ptrdiff_t>(state_flag_offset),
                bytes.begin() + static_cast<std::ptrdiff_t>(state_flag_offset + 4U));
    bytes[8] = 1;
    bytes[9] = 0;
    bytes[10] = 0;
    bytes[11] = 0;
    const std::uint64_t legacy_checksum = checksum(bytes, bytes.size() - 8U);
    write_u64_le(bytes, bytes.size() - 8U, legacy_checksum);
    {
        std::ofstream output(legacy_path, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        assert(static_cast<bool>(output));
    }
    Model loaded_legacy = Model::load(legacy_path);
    assert(loaded_legacy.optimizer_steps() == 0U);
    assert(loaded_legacy.forward(inputs) == legacy_source.forward(inputs));

    // Invalid optimizer settings are rejected before model/optimizer updates.
    const auto steps_before_invalid = restored.training_steps();
    bool rejected_invalid_config = false;
    AdamWConfig invalid = optimizer_config;
    invalid.beta1 = 1.0F;
    try {
        (void)restored.train_step_adamw(inputs, targets, 0.005F, invalid);
    } catch (const std::invalid_argument&) {
        rejected_invalid_config = true;
    }
    assert(rejected_invalid_config);
    assert(restored.training_steps() == steps_before_invalid);

    std::filesystem::remove(checkpoint_path, ignored);
    std::filesystem::remove(legacy_path, ignored);
    std::filesystem::remove(mismatch_path, ignored);
    return 0;
}
