#pragma once

#include "gpt.h"

#include <string>
#include <string_view>
#include <unordered_map>

namespace gpt {

class Tokenizer {
public:
    static constexpr Token byte_vocab = 257;
    static constexpr Token bpe_vocab = 50257;

    explicit Tokenizer(const std::filesystem::path& ranks = {});
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    Token vocab() const { return tokens_.empty() ? byte_vocab : static_cast<Token>(tokens_.size() + 1); }
    Token end_of_text() const { return vocab() - 1; }
    std::vector<Token> encode(std::string_view text) const;
    std::string decode(std::span<const Token> ids) const;

private:
    void encode_piece(std::string_view piece, std::vector<Token>& result) const;
    std::vector<std::string> tokens_;
    std::unordered_map<std::string_view, Token> ranks_;
};

} // namespace gpt
