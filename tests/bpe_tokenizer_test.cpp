#include "queen/tokenizer/bpe_tokenizer.hpp"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

void write_u32(std::ofstream& output, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
        output.put(static_cast<char>((value >> shift) & 0xffU));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        const queen::tokenizer::BpeTokenizer trained(argv[1]);
        const std::string russian = "Привет, мир! QUEEN uses English too.";
        const std::string english = "Hello, bilingual tokenizer.";
        assert(trained.vocabulary_size() == 8192U);
        assert(trained.active_vocabulary_size() >= 256U);
        assert(trained.decode(trained.encode(russian)) == russian);
        assert(trained.decode(trained.encode(english)) == english);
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

    const std::string mixed = "hello — привет! Hello, world.";
    const auto ids = tokenizer.encode(mixed);
    assert(!ids.empty());
    assert(ids.front() == 256U); // The learned "he" merge is applied.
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
