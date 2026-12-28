#include "queen/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

void write_u32(std::ofstream& output, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
        output.put(static_cast<char>((value >> shift) & 0xffU));
    }
}

std::uint32_t read_u32(std::ifstream& input) {
    const auto a = static_cast<std::uint32_t>(input.get());
    const auto b = static_cast<std::uint32_t>(input.get());
    const auto c = static_cast<std::uint32_t>(input.get());
    const auto d = static_cast<std::uint32_t>(input.get());
    return a | (b << 8U) | (c << 16U) | (d << 24U);
}

std::uint64_t read_u64(std::ifstream& input) {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(input.get())) << shift;
    }
    return value;
}

void test_python_trained_model(const char* model_path,
                               const char* token_path,
                               const char* text_path) {
    const queen::tokenizer::BpeTokenizer tokenizer(model_path);
    std::ifstream raw_input(text_path, std::ios::binary);
    assert(static_cast<bool>(raw_input));
    const std::string raw((std::istreambuf_iterator<char>(raw_input)),
                          std::istreambuf_iterator<char>());

    std::ifstream token_input(token_path, std::ios::binary);
    assert(static_cast<bool>(token_input));
    char magic[8]{};
    token_input.read(magic, 8);
    const char expected_magic[8] = {'Q', 'N', 'T', 'O', 'K', '0', '1', '\0'};
    assert(std::equal(std::begin(magic), std::end(magic), std::begin(expected_magic)));
    assert(read_u32(token_input) == tokenizer.vocabulary_size());
    assert(read_u32(token_input) == tokenizer.active_vocabulary_size());
    const std::uint64_t count = read_u64(token_input);
    std::vector<std::uint32_t> python_ids(static_cast<std::size_t>(count));
    for (auto& token : python_ids) token = read_u32(token_input);
    assert(token_input.peek() == std::char_traits<char>::eof());

    const auto cpp_ids = tokenizer.encode(raw);
    assert(cpp_ids == python_ids);
    assert(tokenizer.decode(cpp_ids) == raw);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4) {
        test_python_trained_model(argv[1], argv[2], argv[3]);
        return 0;
    }
    assert(argc == 1);

    const auto path = std::filesystem::temp_directory_path() / "queen_bpe_tokenizer_test.model";
    {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        const char magic[8] = {'Q', 'N', 'B', 'P', 'E', '0', '1', '\0'};
        output.write(magic, 8);
        write_u32(output, 8192U);
        write_u32(output, 1U);
        write_u32(output, static_cast<std::uint32_t>('h'));
        write_u32(output, static_cast<std::uint32_t>('e'));
        assert(static_cast<bool>(output));
    }

    const queen::tokenizer::BpeTokenizer tokenizer(path);
    assert(tokenizer.vocabulary_size() == 8192U);
    assert(tokenizer.active_vocabulary_size() == 257U);
    assert(tokenizer.merge_count() == 1U);
    assert(tokenizer.fingerprint() != 0U);

    const std::string mixed = "hello — привет! Hello, world.";
    const auto ids = tokenizer.encode(mixed);
    assert(!ids.empty());
    assert(ids.front() == 256U);
    assert(tokenizer.decode(ids) == mixed);

    const std::vector<std::uint32_t> unknown{257U};
    bool rejected = false;
    try {
        (void)tokenizer.decode(unknown);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    assert(rejected);

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return 0;
}
