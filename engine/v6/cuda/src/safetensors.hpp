// phonon_cuda: zero-copy mmap safetensors reader.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "json.hpp"

namespace ph {

struct TensorInfo {
  std::string name;
  std::string dtype;  // "BF16", "F16", "F32", "U32", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // into the mmap
  size_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

class SafeTensors {
 public:
  SafeTensors() = default;
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;
  ~SafeTensors() { close(); }

  void open(const std::string& path) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    PH_CHECK(fd_ >= 0, "open %s", path.c_str());
    struct stat st;
    PH_CHECK(fstat(fd_, &st) == 0, "stat %s", path.c_str());
    size_ = size_t(st.st_size);
    base_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    PH_CHECK(base_ != MAP_FAILED, "mmap %s", path.c_str());
    uint64_t hn;
    memcpy(&hn, base_, 8);
    PH_CHECK(8 + hn <= size_, "bad header %s", path.c_str());
    Json h = json_parse((const char*)base_ + 8, size_t(hn));
    const uint8_t* data0 = base_ + 8 + hn;
    for (auto& kv : h.obj) {
      if (kv.first == "__metadata__") continue;
      TensorInfo t;
      t.name = kv.first;
      t.dtype = kv.second["dtype"].str;
      for (auto& s : kv.second["shape"].arr) t.shape.push_back(s.as_int());
      int64_t o0 = kv.second["data_offsets"][0].as_int(), o1 = kv.second["data_offsets"][1].as_int();
      t.data = data0 + o0;
      t.nbytes = size_t(o1 - o0);
      tensors_[t.name] = t;
    }
  }
  void close() {
    if (base_ && base_ != MAP_FAILED) munmap((void*)base_, size_);
    if (fd_ >= 0) ::close(fd_);
    base_ = nullptr;
    fd_ = -1;
  }
  bool has(const std::string& n) const { return tensors_.count(n) != 0; }
  const TensorInfo& get(const std::string& n) const {
    auto it = tensors_.find(n);
    PH_CHECK(it != tensors_.end(), "missing tensor %s in %s", n.c_str(), path_.c_str());
    return it->second;
  }
  const std::unordered_map<std::string, TensorInfo>& all() const { return tensors_; }
  const uint8_t* base() const { return base_; }
  size_t size() const { return size_; }
  // advise the kernel to read ahead the whole file (call before bulk upload)
  void prefetch() const {
    if (base_) madvise((void*)base_, size_, MADV_SEQUENTIAL | MADV_WILLNEED);
  }

 private:
  std::string path_;
  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  std::unordered_map<std::string, TensorInfo> tensors_;
};

}  // namespace ph
