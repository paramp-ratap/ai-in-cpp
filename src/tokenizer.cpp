#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace gpt {
namespace {

enum class Category { letter, number, space, other };

struct Range {
    std::uint32_t first;
    std::uint32_t last;
    Category category;
};

constexpr Range categories[] = {
#include "unicode_categories.inc"
};

Category category(std::uint32_t point) {
    if ((point >= 0x09 && point <= 0x0D) || point == 0x20 || point == 0x85 ||
        point == 0xA0 || point == 0x1680 || (point >= 0x2000 && point <= 0x200A) ||
        point == 0x2028 || point == 0x2029 || point == 0x202F ||
        point == 0x205F || point == 0x3000)
        return Category::space;
    const auto* range = std::lower_bound(std::begin(categories), std::end(categories), point,
        [](const Range& candidate, auto value) { return candidate.last < value; });
    return range != std::end(categories) && range->first <= point ? range->category : Category::other;
}

struct Character {
    std::size_t offset;
    Category category;
};

std::vector<Character> characters(std::string_view text) {
    std::vector<Character> result;
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i]);
        auto length = std::size_t{1};
        std::uint32_t point = first;
        if (first >= 0xC2 && first <= 0xF4) {
            length = first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
            point = first & (0x7Fu >> length);
            if (length <= text.size() - i) {
                for (std::size_t j = 1; j < length; ++j) {
                    const auto byte = static_cast<unsigned char>(text[i + j]);
                    if ((byte & 0xC0) != 0x80) {
                        length = 0;
                        break;
                    }
                    point = (point << 6) | (byte & 0x3F);
                }
            } else {
                length = 0;
            }
            constexpr std::array minimum{0u, 0u, 0x80u, 0x800u, 0x10000u};
            if (length == 0 || point < minimum[length] || point > 0x10FFFF ||
                (point >= 0xD800 && point <= 0xDFFF)) {
                point = 0xFFFD;
                length = 1;
            }
        } else if (first >= 0x80) {
            point = 0xFFFD;
        }
        result.push_back({i, category(point)});
        i += length;
    }
    result.push_back({text.size(), Category::other});
    return result;
}

std::string from_base64(std::string_view encoded) {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto end = encoded.find_last_not_of('=') + 1;
    if (encoded.empty() || end == 0 || encoded.size() % 4 != 0 || encoded.size() - end > 2)
        throw std::runtime_error("malformed base64 in BPE rank file");
    std::string result;
    std::uint32_t accumulator = 0;
    int bits = 0;
    for (std::size_t i = 0; i < end; ++i) {
        const auto digit = alphabet.find(encoded[i]);
        if (digit == std::string_view::npos)
            throw std::runtime_error("malformed base64 in BPE rank file");
        accumulator = (accumulator << 6) | static_cast<std::uint32_t>(digit);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            result.push_back(static_cast<char>((accumulator >> bits) & 0xFF));
        }
    }
    if ((accumulator & ((1u << bits) - 1)) != 0)
        throw std::runtime_error("malformed base64 in BPE rank file");
    return result;
}

} // namespace

Tokenizer::Tokenizer(const std::filesystem::path& path) {
    if (path.empty()) return;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("could not open the BPE rank file");
    for (std::string line; std::getline(file, line);) {
        std::istringstream row(line);
        std::string encoded;
        std::string trailing;
        Token rank;
        if (!(row >> encoded >> rank) || row >> trailing || rank >= bpe_vocab - 1)
            throw std::runtime_error("malformed entry in BPE rank file");
        if (rank >= tokens_.size()) tokens_.resize(rank + 1);
        if (!tokens_[rank].empty())
            throw std::runtime_error("malformed or duplicate entry in BPE rank file");
        tokens_[rank] = from_base64(encoded);
    }
    for (Token i = 0; i < tokens_.size(); ++i) {
        if (tokens_[i].empty() || !ranks_.emplace(tokens_[i], i).second)
            throw std::runtime_error("BPE ranks must be contiguous and have distinct byte strings");
    }
    for (unsigned byte = 0; byte < 256; ++byte) {
        const char character = static_cast<char>(byte);
        if (!ranks_.contains(std::string_view(&character, 1)))
            throw std::runtime_error("BPE rank file is missing a single-byte token");
    }
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<Token>& result) const {
    const auto whole = ranks_.find(piece);
    if (whole != ranks_.end()) {
        result.push_back(whole->second);
        return;
    }

    struct Boundary { std::size_t previous, next; };
    struct Merge { Token rank; std::size_t first, middle, end; };
    const auto lower_priority = [](const Merge& a, const Merge& b) {
        return a.rank == b.rank ? a.first > b.first : a.rank > b.rank;
    };
    std::priority_queue<Merge, std::vector<Merge>, decltype(lower_priority)> merges(lower_priority);
    const auto size = piece.size();
    std::vector<Boundary> boundaries(size + 1);
    for (std::size_t i = 0; i <= size; ++i) boundaries[i] = {i == 0 ? size : i - 1, i + 1};
    const auto queue_pair = [&](std::size_t first) {
        const auto middle = boundaries[first].next;
        if (middle == size) return;
        const auto end = boundaries[middle].next;
        const auto rank = ranks_.find(piece.substr(first, end - first));
        if (rank != ranks_.end()) merges.push({rank->second, first, middle, end});
    };
    for (std::size_t i = 0; i < size; ++i) queue_pair(i);
    while (!merges.empty()) {
        const auto [rank, first, middle, end] = merges.top();
        merges.pop();
        if (boundaries[first].next != middle || boundaries[middle].next != end) continue;
        boundaries[first].next = end;
        boundaries[end].previous = first;
        boundaries[middle].next = size;
        queue_pair(first);
        if (first != 0) queue_pair(boundaries[first].previous);
    }
    for (std::size_t i = 0; i < size; i = boundaries[i].next)
        result.push_back(ranks_.at(piece.substr(i, boundaries[i].next - i)));
}

std::vector<Token> Tokenizer::encode(std::string_view text) const {
    std::vector<Token> result;
    if (tokens_.empty()) {
        result.reserve(text.size());
        for (const unsigned char byte : text) result.push_back(byte);
        return result;
    }
    constexpr std::array<std::string_view, 7> contractions{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    const auto chars = characters(text);
    const auto size = chars.size() - 1;
    for (std::size_t start = 0; start < size;) {
        std::size_t end = start;
        const auto offset = chars[start].offset;
        if (text[offset] == '\'') {
            for (const auto ending : contractions) {
                if (text.substr(offset).starts_with(ending)) {
                    end += ending.size();
                    break;
                }
            }
        }
        if (end == start) {
            if (text[offset] == ' ' && start + 1 < size && chars[start + 1].category != Category::space)
                ++end;
            const auto kind = chars[end].category;
            do { ++end; } while (end < size && chars[end].category == kind);
            // The original regex leaves one whitespace character before the next word
            // when the run has room for its negative lookahead.
            if (kind == Category::space && end < size && end - start > 1) --end;
        }
        encode_piece(text.substr(offset, chars[end].offset - offset), result);
        start = end;
    }
    return result;
}

std::string Tokenizer::decode(std::span<const Token> ids) const {
    std::string result;
    for (const auto id : ids) {
        if (id >= vocab()) throw std::invalid_argument("cannot decode token outside the vocabulary");
        if (id == end_of_text()) continue;
        if (tokens_.empty()) result.push_back(static_cast<char>(id));
        else result += tokens_[id];
    }
    return result;
}

} // namespace gpt
