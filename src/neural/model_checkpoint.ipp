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

void append_matrix(std::vector<std::uint8_t>& output, const Matrix& values) {
    for (const auto& row : values) append_vector(output, row);
}

std::uint64_t checkpoint_checksum(const std::vector<std::uint8_t>& bytes,
                                  std::size_t count) {
    // FNV-1a 64-bit detects accidental corruption; it is not cryptographic.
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
    // Per layer: 16 width-by-width-equivalent weight blocks and 15 vectors.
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
                     std::size_t limit,
                     std::size_t position = 0)
        : bytes_(bytes), limit_(limit), position_(position) {
        if (position_ > limit_) {
            throw std::runtime_error("QUEEN checkpoint reader starts outside the file");
        }
    }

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
    std::size_t position_;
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

        // The temporary file is in the destination directory to keep rename
        // on the same filesystem. POSIX and Android replace the destination
        // atomically; failures leave the previous checkpoint untouched.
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

    CheckpointReader reader(bytes, bytes.size() - kCheckpointTrailerBytes, 8);
    if (reader.read_u32() != kCheckpointVersion) {
        throw std::runtime_error("QUEEN checkpoint version is not supported");
    }

    ModelConfig config;
    config.vocabulary_size = reader.read_u32();
    config.context_length = reader.read_u32();
    config.embedding_dim = reader.read_u32();
    config.layer_count = reader.read_u32();
    config.attention_head_count = reader.read_u32();
    config.initialization_seed = reader.read_u64();
    const std::uint64_t saved_training_steps = reader.read_u64();
    const std::uint64_t saved_parameter_count = reader.read_u64();

    const std::uint64_t expected_count = expected_parameter_count(config);
    if (saved_parameter_count != expected_count) {
        throw std::runtime_error("QUEEN checkpoint parameter count does not match its configuration");
    }
    const std::uint64_t expected_size = kCheckpointHeaderBytes +
        expected_count * sizeof(float) + kCheckpointTrailerBytes;
    if (file_size != expected_size) {
        throw std::runtime_error("QUEEN checkpoint length does not match its parameter layout");
    }

    CheckpointReader trailer(bytes, bytes.size());
    // The checksum is the final uint64 in the file.
    CheckpointReader checksum_reader(bytes, bytes.size(),
                                     bytes.size() - kCheckpointTrailerBytes);
    const std::uint64_t stored_checksum = checksum_reader.read_u64();
    if (stored_checksum != checkpoint_checksum(bytes, bytes.size() -
                                               kCheckpointTrailerBytes)) {
        throw std::runtime_error("QUEEN checkpoint checksum mismatch; file may be corrupted");
    }

    // Only construct the model after validating the complete header, dimensions,
    // declared parameter count, exact file length, and checksum.
    Model model(config);
    auto& impl = *model.impl_;

    read_matrix(reader, impl.token_embeddings);
    read_matrix(reader, impl.position_embeddings);
    read_vector(reader, impl.final_norm);

    for (auto& layer : impl.layers) {
        auto& attention = layer.attention;
        read_vector(reader, attention.norm_scale);
        read_matrix(reader, attention.query_weights);
        read_vector(reader, attention.query_bias);
        read_matrix(reader, attention.key_weights);
        read_vector(reader, attention.key_bias);
        read_matrix(reader, attention.value_weights);
        read_vector(reader, attention.value_bias);
        read_matrix(reader, attention.output_weights);
        read_vector(reader, attention.output_bias);

        auto& feed_forward = layer.feed_forward;
        read_vector(reader, feed_forward.norm_scale);
        read_matrix(reader, feed_forward.gate_weights);
        read_vector(reader, feed_forward.gate_bias);
        read_matrix(reader, feed_forward.up_weights);
        read_vector(reader, feed_forward.up_bias);
        read_matrix(reader, feed_forward.down_weights);
        read_vector(reader, feed_forward.down_bias);
    }

    if (reader.remaining() != 0) {
        throw std::runtime_error("QUEEN checkpoint parameter payload has an unexpected length");
    }
    impl.training_step_count = saved_training_steps;
    return model;
}
