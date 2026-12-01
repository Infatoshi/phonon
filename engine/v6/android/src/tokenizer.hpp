// phonon_cuda: exact C++ reimplementation of the HF `tokenizers` fast tokenizer used by the v6 bundle
// (tokenizer.json: added special tokens -> o200k-style Split regex -> ByteLevel(use_regex=false) ->
// BPE with ignore_merges). Plus Python-compatible string helpers used by the server.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ph {

class Tokenizer {
 public:
  // Parses tokenizer.json (vocab, merges, added_tokens) and validates the pipeline matches what this
  // implementation reproduces. Returns false (and prints why) on any mismatch.
  bool load(const std::string& tokenizer_json_path);
  // == AutoTokenizer.encode(text, add_special_tokens=False). Invalid UTF-8 input bytes are first
  // replaced by U+FFFD (HF cannot receive invalid UTF-8 at all).
  std::vector<int> encode(const std::string& utf8) const;
  // == tok.decode(ids) (skip_special_tokens=False, no cleanup; invalid UTF-8 -> U+FFFD like Rust
  // String::from_utf8_lossy). Unknown ids are skipped like HF.
  std::string decode(const std::vector<int>& ids) const;
  // == tok.decode([id])
  std::string token_text(int id) const;

  int vocab_size() const { return int(tok_bytes_.size()); }  // incl. added tokens
  int token_id(const std::string& added_or_vocab_bytes) const;  // raw-bytes lookup, -1 if absent
  double load_ms() const { return load_ms_; }

 private:
  struct Special { std::string text; int id; };
  // open-addressing hash: raw token bytes -> id
  std::string arena_;                       // concatenated raw bytes of vocab tokens
  std::vector<uint32_t> off_, len_;         // per vocab id (base vocab only) into arena_
  std::vector<int32_t> vtab_;               // hash slots -> id or -1
  uint64_t vmask_ = 0;
  // merges: (left id, right id) -> (rank, new id)
  struct MergeSlot { uint64_t key; int32_t rank; int32_t id; };
  std::vector<MergeSlot> mtab_;
  uint64_t mmask_ = 0;
  int byte_id_[256];
  std::vector<std::string> tok_bytes_;      // id -> bytes emitted on decode
  std::vector<Special> specials_;           // sorted by length desc
  int n_base_ = 0;
  double load_ms_ = 0;

  int vocab_find(const char* p, size_t n) const;
  void vocab_insert(int id);
  const MergeSlot* merge_find(int a, int b) const;
  void merge_insert(int a, int b, int rank, int id);
  void encode_segment(const std::string& s, std::vector<int>& out) const;
  void bpe(const char* p, size_t n, std::vector<int>& out) const;
};

// Python str.strip() (Unicode whitespace: ASCII \t\n\v\f\r\x1c-\x1f space, plus Zs / B / S).
std::string py_strip(const std::string& s);
// re.sub(r"[^\w']", "", s.lower()) with Python 3.12 (Unicode 15.0) semantics.
std::string tnorm(const std::string& s);
// Python str.lower() (full lowercase incl. U+0130 and Final_Sigma).
std::string py_lower(const std::string& s);
// Rust String::from_utf8_lossy / Python bytes.decode('utf-8', 'replace').
std::string utf8_lossy(const std::string& bytes);

}  // namespace ph
