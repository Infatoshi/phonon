// Pure Objective-C++17 byte-level BPE tokenizer (HF `tokenizers` tokenizer.json, o200k-style).
// Parity target: tokenizers 0.23 `encode(s, add_special_tokens=False).ids` and `decode(ids)`.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pm {

struct TokenizerImpl;

struct Tokenizer {
  bool load(const std::string& tokenizer_json_path, std::string* err);
  std::vector<int> encode(const std::string& utf8) const;  // == tokenizers encode(s, add_special_tokens=False).ids
  std::string decode(const std::vector<int>& ids) const;    // == tokenizers decode(ids) (skip_special_tokens=True)
  int vocab_size() const;                                   // == get_vocab_size(with_added_tokens=True)

 private:
  std::shared_ptr<const TokenizerImpl> impl_;
};

namespace detail {
// Character-class bits used by the pre-tokenizer (exposed for tests).
enum : uint8_t {
  kCpL = 1,      // \p{L}
  kCpN = 2,      // \p{N}
  kCpWS = 4,     // \s (Unicode White_Space)
  kCpA = 8,      // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
  kCpB = 16,     // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  kCpCRLF = 32,  // [\r\n]
};
uint8_t cp_flags(uint32_t cp);
// Split-regex pre-tokenization of text that contains no added tokens (raw UTF-8 pieces).
std::vector<std::string> pretokenize(const std::string& segment);
}  // namespace detail

}  // namespace pm
