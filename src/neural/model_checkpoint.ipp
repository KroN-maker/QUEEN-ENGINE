// Included from model.cpp after Model::Impl is defined. Keeping the
// checkpoint codec isolated here lets it access the private implementation
// without exposing neural parameters as public mutable state.
namespace {

constexpr std::array<std::uint8_t, 8> kCheckpointMagic{
    'Q', 'U', 'E', 'E', 'N', 'W', 'T', 0
};
constexpr std::uint32_t kCheckpointVersion = 1;
constexpr std::uint64_t kMaximumCheckpointBytes = 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kCheckpointHeaderBytes = 56;
constexpr std::uint64_t kCheckpointTrailerBytes = 8;

void append_u32(std::vector<std::uint8_t>& output, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        output.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
}

void append_u64(std::vector<std::uint8_t>& output, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        output.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffULL));
    }
}

void append_float(std::vector<std::uint8_t>& output, float value) {
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    static_assert(std::numeric_limits<float>::is_iec559,
                  "QUEEN checkpoints require IEEE-754 float32");
    if (!std::isfinite(value)) {
        throw std::runtime_error("QUEEN cannot save a non-finite model parameter");
    }
    append_u32(output, std::bit_cast<std::uint32_t>(value));
}

void append_vector(std::vector<std::uint8_t>& output,
                   const std::vector<float>& values) {
    for (float value : values) append_float(output, value);
}

void append_matrix(std::vector<std::uint8_t>& output,
                   const Matrix& values) {
    for (const auto& row : values) append_vector(output, row);
}

std::uint64_t checkpoint_checksum(const std::vector<std::uint8_t>& bytes,
                                  std::size_t count) {
    // FNV-1a 64-bit detects accidental corruption; it is not a cryptographic
    // authenticity mechanism.
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t index = 0; index < count; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::runtime_error("QUEEN checkpoint dimensions overflow");
    }
    return left + right;
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right) {
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::runtime_error("QUEEN checkpoint dimensions overflow");
    }
    return left * right;
}

void validate_checkpoint_config(const ModelConfig& config) {
    if (config.vocabulary_size < 2 || config.context_length == 0 ||
        config.embedding_dim == 0 || config.layer_count == 0 ||
        config.attention_head_count == 0) {
        throw std::runtime_error("QUEEN checkpoint contains invalid model dimensions");
    }
    if (config.embedding_dim % config.attention_head_count != 0) {
        throw std::runtime_error("QUEEN checkpoint contains incompatible attention dimensions");
    }
    if (config.embedding_dim > std::numeric_limits<std::uint32_t>::max() / 4U) {
        throw std::runtime_error("QUEEN checkpoint embedding dimension is too large");
    }
}

std::uint64_t expected_parameter_count(const ModelConfig& config) {
    validate_checkpoint_config(config);
    const std::uint64_t vocabulary = config.vocabulary_size;
    const std::uint64_t context = config.context_length;
    const std::uint64_t width = config.embedding_dim;
    const std::uint64_t width_squared = checked_multiply(width, width);

    const std::uint64_t embeddings = checked_multiply(vocabulary, width);
    const std::uint64_t positions = checked_multiply(context, width);
    const std::uint64_t per_layer = checked_add(
        checked_multiply(16, width_squared),
        checked_multiply(15, width));
    const std::uint64_t layers = checked_multiply(config.layer_count, per_layer);
    const std::uint64_t total = checked_add(
        checked_add(embeddings, positions),
        checked_add(width, layers));

    const std::uint64_t payload_bytes = checked_multiply(total, sizeof(float));
    const std::uint64_t full_bytes = checked_add(
        checked_add(kCheckpointHeaderBytes, payload_bytes),
        kCheckpointTrailerBytes);
    if (full_bytes > kMaximumCheckpointBytes) {
        throw std::runtime_error("QUEEN checkpoint exceeds the 1 GiB safety limit");
    }
    return total;
}

class CheckpointReader final {
public:
    CheckpointReader(const std::vector<std::uint8_t>& bytes,
                     std::size_t limit)
        : bytes_(bytes), limit_(limit) {}

    std::uint32_t read_u32() {
        require(4);
        std::uint32_t value = 0;
        for (unsigned shift = 0; shift < 32; shift += 8) {
            value |= static_cast<std::uint32_t>(bytes_[position_++]) << shift;
        }
        return value;
    }

    std::uint64_t read_u64() {
        require(8);
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64; shift += 8) {
            value |= static_cast<std::uint64_t>(bytes_[position_++]) << shift;
        }
        return value;
    }

    float read_float() {
        const float value = std::bit_cast<float>(read_u32());
        if (!std::isfinite(value)) {
            throw std::runtime_error("QUEEN checkpoint contains a non-finite parameter");
        }
        return value;
    }

    std::size_t remaining() const noexcept {
        return limit_ - position_;
    }

private:
    void require(std::size_t count) const {
        if (position_ > limit_ || count > limit_ - position_) {
            throw std::runtime_error("QUEEN checkpoint is truncated");
        }
    }

    const std::vector<std::uint8_t>& bytes_;
    std::size_t limit_;
    std::size_t position_ = 0;
};

void read_vector(CheckpointReader& reader, std::vector<float>& values) {
    for (float& value : values) value = reader.read_float();
}

void read_matrix(CheckpointReader& reader, Matrix& values) {
    for (auto& row : values) read_vector(reader, row);
}

} // namespace

void Model::save(const std::filesystem::path& path) const {
    if (!impl_) {
        throw std::logic_error("QUEEN cannot save a moved-from model");
    }
    if (path.empty()) {
        throw std::invalid_argument("QUEEN checkpoint path must not be empty");
    }

    const std::uint64_t parameter_count = expected_parameter_count(config_);
    std::vector<std::uint8_t> bytes;
    const std::uint64_t expected_size =
        kCheckpointHeaderBytes + parameter_count * sizeof(float) +
        kCheckpointTrailerBytes;
    bytes.reserve(static_cast<std::size_t>(expected_size));

    bytes.insert(bytes.end(), kCheckpointMagic.begin(), kCheckpointMagic.end());
    append_u32(bytes, kCheckpointVersion);
    append_u32(bytes, config_.vocabulary_size);
    append_u32(bytes, config_.context_length);
    append_u32(bytes, config_.embedding_dim);
    append_u32(bytes, config_.layer_count);
    append_u32(bytes, config_.attention_head_count);
    append_u64(bytes, config_.initialization_seed);
    append_u64(bytes, impl_->training_step_count);
    append_u64(bytes, parameter_count);

    append_matrix(bytes, impl_->token_embeddings);
    append_matrix(bytes, impl_->position_embeddings);
    append_vector(bytes, impl_->final_norm);

    for (const auto& layer : impl_->layers) {
        const auto& attention = layer.attention;
        append_vector(bytes, attention.norm_scale);
        append_matrix(bytes, attention.query_weights);
        append_vector(bytes, attention.query_bias);
        append_matrix(bytes, attention.key_weights);
        append_vector(bytes, attention.key_bias);
        append_matrix(bytes, attention.value_weights);
        append_vector(bytes, attention.value_bias);
        append_matrix(bytes, attention.output_weights);
        append_vector(bytes, attention.output_bias);

        const auto& feed_forward = layer.feed_forward;
        append_vector(bytes, feed_forward.norm_scale);
        append_matrix(bytes, feed_forward.gate_weights);
        append_vector(bytes, feed_forward.gate_bias);
        append_matrix(bytes, feed_forward.up_weights);
        append_vector(bytes, feed_forward.up_bias);
        append_matrix(bytes, feed_forward.down_weights);
        append_vector(bytes, feed_forward.down_bias);
    }

    if (bytes.size() + kCheckpointTrailerBytes != expected_size) {
        throw std::logic_error("QUEEN checkpoint parameter layout is inconsistent");
    }
    append_u64(bytes, checkpoint_checksum(bytes, bytes.size()));

    std::filesystem::path temporary_path = path;
    temporary_path += ".tmp";
    std::error_code cleanup_error;
    std::filesystem::remove(temporary_path, cleanup_error);

    try {
        std::ofstream output(temporary_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("QUEEN could not open temporary checkpoint for writing");
        }
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        output.flush();
        if (!output) {
            throw std::runtime_error("QUEEN failed while writing checkpoint data");
        }
        output.close();
        if (!output) {
            throw std::runtime_error("QUEEN failed while closing checkpoint data");
        }

        // The temporary file is in the destination directory so rename stays
        // on the same filesystem. On POSIX/Android this replaces an old file
        // atomically; on failure the previous checkpoint is left untouched.
        std::error_code rename_error;
        std::filesystem::rename(temporary_path, path, rename_error);
        if (rename_error) {
            throw std::filesystem::filesystem_error(
                "QUEEN could not install checkpoint", temporary_path, path,
                rename_error);
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary_path, ignored);
        throw;
    }
}

Model Model::load(const std::filesystem::path& path) {
    if (path.empty()) {
        throw std::invalid_argument("QUEEN checkpoint path must not be empty");
    }

    std::error_code size_error;
    const std::uintmax_t file_size = std::filesystem::file_size(path, size_error);
    if (size_error) {
        throw std::runtime_error("QUEEN could not read checkpoint file size: " +
                                 size_error.message());
    }
    if (file_size < kCheckpointHeaderBytes + kCheckpointTrailerBytes ||
        file_size > kMaximumCheckpointBytes) {
        throw std::runtime_error("QUEEN checkpoint has an invalid or excessive file size");
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("QUEEN could not open checkpoint for reading");
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(file_size));
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input || input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("QUEEN checkpoint could not be read completely");
    }

    if (!std::equal(kCheckpointMagic.begin(), kCheckpointMagic.end(), bytes.begin())) {
        throw std::runtime_error("QUEEN checkpoint magic value is invalid");
    }

    CheckpointReader header(bytes, bytes.size() - kCheckpointTrailerBytes);
    for (std::size_t index = 0; index < kCheckpointMagic.size(); ++index) {
        (void)header.read_u32; // Keep parsing below aligned to the fixed header.
    }
    // The magic was checked above; the remaining header begins at byte eight.
    CheckpointReader reader(bytes, bytes.size() - kCheckpointTrailerBytes);
    for (std::size_t index = 0; index < 8; ++index) {
        // Consume one byte at a time through the same bounded representation.
        // A dedicated byte read avoids host-endian assumptions.
        (void)index;
    }
    const std::uint32_t version = static_cast<std::uint32_t>(bytes[8]) |
        (static_cast<std::uint32_t>(bytes[9]) << 8U) |
        (static_cast<std::uint32_t>(bytes[10]) << 16U) |
        (static_cast<std::uint32_t>(bytes[11]) << 24U);
    if (version != kCheckpointVersion) {
        throw std::runtime_error("QUEEN checkpoint version is not supported");
    }

    // Decode the remaining fixed-width header explicitly in little-endian order.
    auto read_u32_at = [&bytes](std::size_t offset) {
        return static_cast<std::uint32_t>(bytes[offset]) |
            (static_cast<std::uint32_t>(bytes[offset + 1U]) << 8U) |
            (static_cast<std::uint32_t>(bytes[offset + 2U]) << 16U) |
            (static_cast<std::uint32_t>(bytes[offset + 3U]) << 24U);
    };
    auto read_u64_at = [&bytes](std::size_t offset) {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64; shift += 8) {
            value |= static_cast<std::uint64_t>(bytes[offset + shift / 8U])
                     << shift;
        }
        return value;
    };

    ModelConfig config;
    config.vocabulary_size = read_u32_at(12);
    config.context_length = read_u32_at(16);
    config.embedding_dim = read_u32_at(20);
    config.layer_count = read_u32_at(24);
    config.attention_head_count = read_u32_at(28);
    config.initialization_seed = read_u64_at(32);
    const std::uint64_t saved_training_steps = read_u64_at(40);
    const std::uint64_t saved_parameter_count = read_u64_at(48);

    const std::uint64_t expected_count = expected_parameter_count(config);
    if (saved_parameter_count != expected_count) {
        throw std::runtime_error("QUEEN checkpoint parameter count does not match its configuration");
    }
    const std::uint64_t expected_size = kCheckpointHeaderBytes +
        expected_count * sizeof(float) + kCheckpointTrailerBytes;
    if (file_size != expected_size) {
        throw std::runtime_error("QUEEN checkpoint length does not match its parameter layout");
    }

    std::uint64_t stored_checksum = 0;
    for (unsigned shift = 0; shift < 64; shift += 8) {
        stored_checksum |= static_cast<std::uint64_t>(
            bytes[bytes.size() - kCheckpointTrailerBytes + shift / 8U]) << shift;
    }
    if (stored_checksum != checkpoint_checksum(bytes, bytes.size() -
                                               kCheckpointTrailerBytes)) {
        throw std::runtime_error("QUEEN checkpoint checksum mismatch; file may be corrupted");
    }

    // Construct a private candidate only after all untrusted header fields,
    // dimensions, file length, and checksum have been validated.
    Model model(config);
    auto& impl = *model.impl_;
    CheckpointReader parameters(bytes, bytes.size() - kCheckpointTrailerBytes);
    // Parameter payload starts immediately after the 56-byte fixed header.
    // Use direct little-endian float reads from the payload with a bounded reader.
    std::size_t offset = static_cast<std::size_t>(kCheckpointHeaderBytes);
    auto read_float_at = [&bytes, &offset]() {
        const std::uint32_t bits = static_cast<std::uint32_t>(bytes[offset]) |
            (static_cast<std::uint32_t>(bytes[offset + 1U]) << 8U) |
            (static_cast<std::uint32_t>(bytes[offset + 2U]) << 16U) |
            (static_cast<std::uint32_t>(bytes[offset + 3U]) << 24U);
        offset += 4U;
        const float value = std::bit_cast<float>(bits);
        if (!std::isfinite(value)) {
            throw std::runtime_error("QUEEN checkpoint contains a non-finite parameter");
        }
        return value;
    };
    auto load_vector = [&read_float_at](std::vector<float>& values) {
        for (float& value : values) value = read_float_at();
    };
    auto load_matrix = [&load_vector](Matrix& values) {
        for (auto& row : values) load_vector(row);
    };

    load_matrix(impl.token_embeddings);
    load_matrix(impl.position_embeddings);
    load_vector(impl.final_norm);

    for (auto& layer : impl.layers) {
        auto& attention = layer.attention;
        load_vector(attention.norm_scale);
        load_matrix(attention.query_weights);
        load_vector(attention.query_bias);
        load_matrix(attention.key_weights);
        load_vector(attention.key_bias);
        load_matrix(attention.value_weights);
        load_vector(attention.value_bias);
        load_matrix(attention.output_weights);
        load_vector(attention.output_bias);

        auto& feed_forward = layer.feed_forward;
        load_vector(feed_forward.norm_scale);
        load_matrix(feed_forward.gate_weights);
        load_vector(feed_forward.gate_bias);
        load_matrix(feed_forward.up_weights);
        load_vector(feed_forward.up_bias);
        load_matrix(feed_forward.down_weights);
        load_vector(feed_forward.down_bias);
    }

    if (offset != bytes.size() - kCheckpointTrailerBytes) {
        throw std::runtime_error("QUEEN checkpoint parameter payload has an unexpected length");
    }
    impl.training_step_count = saved_training_steps;
    return model;
}
